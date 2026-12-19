from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import unittest

import numpy as np
import torch

from powerflow_torch_environment import MicrogridEnv, NamedEnvironment, TensorAction, load_case

try:
    from opendss_environment import (
        Action, EnvironmentConfig, EVSEAction, MicrogridEnv as Reference,
        PhaseAction, Reward, TotalAction,
    )
except ImportError:
    Reference = None


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "opendss_environment"


@unittest.skipUnless(Reference is not None and REFERENCE.is_dir(), "Reference checkout required")
class EnvironmentParityTest(unittest.TestCase):
    def _voltages(self, tensor, reference, nodes, tolerance=1e-4):
        phases = {"1": "a", "2": "b", "3": "c"}
        expected = [reference[bus][phases[phase]] for bus, phase in (node.rsplit(".", 1) for node in nodes)]
        np.testing.assert_allclose(tensor.norm(dim=-1).numpy(), expected, atol=tolerance, rtol=0)

    def test_delta_controls_and_independent_episode_termination(self):
        case = REFERENCE / "tests/fixtures/three_phase_volt_control/config_delta_volt.json"
        env = MicrogridEnv(case, num_envs=2)
        ref = Reference(EnvironmentConfig(case, 2))
        self.addCleanup(ref.close)
        before, _ = ref.reset()
        obs, _ = env.reset(episode_steps=[2, 1])
        nodes = env.case.network.nodes
        self._voltages(obs.voltage_pu[0], {key: val["v_before_pu"] for key, val in before["buses"].items()}, nodes)
        pv = torch.tensor([[[0.02, 0.01]] * 3] * 2, dtype=torch.float64)
        ref_action = Action(pv={"pv1": PhaseAction(dict.fromkeys("abc", 0.02), dict.fromkeys("abc", 0.01))})
        for index in range(2):
            after, expected, _, _, ref_info = ref.step(ref_action)
            obs, reward, ended, failed, info = env.step(TensorAction(pv=pv))
            self.assertFalse(failed.any())
            self.assertEqual(ended.tolist(), [index == 1, index == 0])
            self.assertLess(abs(reward[0].item() - expected), 0.001)
            self._voltages(info["executed_voltage_pu"][0], ref_info["bus_voltages_pu"], nodes)
            if after is not None:
                self._voltages(obs.voltage_pu[0], {key: val["v_before_pu"] for key, val in after["buses"].items()}, nodes)
        obs, _ = env.reset(episode_steps=1, mask=[False, True])
        self.assertEqual(obs.active.tolist(), [False, True])
        self.assertEqual(obs.index.tolist(), [1, 0])

    def test_v2g_window_and_session_energy(self):
        case = REFERENCE / "tests/fixtures/evse_case"
        scope = {"vehicle": {"devices": {"evse": ["c1"]}, "weights": {
            "soc_reserve": 1, "soc_target": 1, "ev_unmet": 1, "ev_infeasibility": 1, "action_variation": 1,
        }, "parameters": {"soc_reserve": {"minimum": 0.55},
                          "ev_infeasibility": {"available_charge_kw": {"c1": 5}}}}}
        env = MicrogridEnv(case, controllers=scope)
        ref = Reference(EnvironmentConfig(case, 4, reward_function=Reward(controllers=scope)))
        self.addCleanup(ref.close)
        env.reset(episode_steps=4)
        ref.reset()
        ids = [item.id for item in env.case.evse]
        power = torch.zeros((1, len(ids), 2), dtype=torch.float64)
        power[0, ids.index("c1")] = torch.tensor([-0.08, 0.06], dtype=torch.float64)
        for _ in range(4):
            _, reward, _, failed, info = env.step(TensorAction(evse=power))
            _, expected, _, _, ref_info = ref.step(Action(evse={"c1": EVSEAction(-0.08, 0.06)}))
            self.assertFalse(failed[0])
            self.assertLess(abs(reward[0].item() - expected), 1e-3)
            for term, details in ref_info["rewards"]["terms"]["vehicle"].items():
                self.assertAlmostEqual(info["rewards"]["terms"]["vehicle"][term][0].item(), details["raw"], places=6)
            for index, identifier in enumerate(ids):
                ev = info["executed_evse"]
                applied = ref_info["executed_action"]["evse"][identifier]
                np.testing.assert_allclose(ev.power_kva[0, index].numpy(),
                                           np.asarray([applied["p_net_total_pu"], applied["q_injection_total_pu"]])
                                           * env.base_kva, atol=1e-10)
                self.assertAlmostEqual(ev.loss_kwh[0, index].item(), applied["conversion_loss_kwh"], places=10)
                self.assertAlmostEqual(ev.unmet_kwh[0, index].item(),
                                       sum(e["unmet_kwh"] for e in applied["events"] if e["event"] == "departure"),
                                       places=10)

    def test_reward_terms_and_teacher_export_agree(self):
        case = REFERENCE / "examples/case5"
        terms = ("feeder_cost", "node_cost", "device_cost", "energy_cost", "import", "reactive", "tracking",
                 "power_violation", "voltage_deviation", "voltage", "unbalance", "branch_overload",
                 "curtailment", "self_consumption", "losses", "throughput", "service")
        scope = {"local": {"buses": ["bus_004"], "devices": {"bess": ["b1"], "pv": ["pv1"]},
                           "weights": dict.fromkeys(terms, 1.0), "parameters": {
                               "power_violation": {"import_limit_kw": 2, "export_limit_kw": 2},
                               "self_consumption": {"solar_export_kwh": 2},
                               "service": {"p_reference_kw": 15, "p_rate": 0.5, "q_reference_kvar": -5,
                                           "q_rate": 0.25, "valid_until": "2026-01-01 00:30Z"},
                           }}}
        profile = {"formulation": "three_phase_ivr", "feed_in_ratio": 0.2}
        env = MicrogridEnv(case, controllers=scope, global_objective="teacher", teacher_profile=profile)
        ref = Reference(EnvironmentConfig(case, 2, reward_function=Reward(
            controllers=scope, global_objective="teacher", teacher_profile=profile)))
        self.addCleanup(ref.close)
        env.reset(episode_steps=2)
        ref.reset()
        ref_action = Action(bess={"b1": TotalAction(0.02, 0.01)}, pv={"pv1": TotalAction(0.005)})
        actual_action = TensorAction(bess=torch.tensor([[[0.02, 0.01]]], dtype=env.dtype),
                                     pv=torch.tensor([[[0.005, 0]]], dtype=env.dtype))
        for _ in range(2):
            _, expected, _, _, ref_info = ref.step(ref_action)
            _, actual, _, failed, info = env.step(actual_action)
            self.assertFalse(failed)
            self.assertAlmostEqual(actual[0].item(), expected, places=3)
            for term in terms:
                self.assertAlmostEqual(info["rewards"]["terms"]["local"][term][0].item(),
                                       ref_info["rewards"]["terms"]["local"][term]["raw"], places=3, msg=term)

    def test_mv_lv_economic_reward_and_invalid_lane(self):
        case = ROOT / "data/switzerland/5bus/config.json"
        scope = {"b1": {"devices": {"bess": ["b1"]}, "buses": ["bus_004_lv"],
                        "weights": {"node_cost": 1.0, "device_cost": 1, "losses": 1, "throughput": 1, "voltage": 1}}}
        data = load_case(case)
        env = MicrogridEnv(data, num_envs=2, controllers=scope)
        start = 15988
        ref = Reference(EnvironmentConfig(case, 3, start_step=start, reward_function=Reward(controllers=scope)))
        self.addCleanup(ref.close)
        ref.reset()
        initial, _ = env.reset(start_step=[start, start + 1], episode_steps=3)
        valid = torch.tensor([[[0.02, 0.006]], [[float("nan"), 0]]], dtype=torch.float64)
        after, _, _, failed, _ = env.step(TensorAction(bess=valid))
        self.assertEqual(failed.tolist(), [False, True])
        self.assertEqual(after.bess_soc[1, 0], initial.bess_soc[1, 0])
        self.assertEqual(after.index[1], initial.index[1])
        for index in range(3):
            observed, _, _, _, expected = ref.step(Action(
                bess={"b1": TotalAction(0.02, 0.006)}, pv={"pv1": TotalAction(0.0)}))
            if index == 0:
                # Compare the first interval again with its explicit fixed-PV
                # command. The lane failure check above used the default action.
                env.reset(start_step=[start, start + 1], episode_steps=3)
            after, reward, _, failed, info = env.step(TensorAction(bess=valid, pv=torch.zeros((2, 1, 2), dtype=env.dtype)))
            self.assertFalse(failed[0])
            self.assertLess(abs(reward[0].item() - expected["reward"]), 0.001)
            self.assertLess(abs(info["rewards"]["controllers"]["b1"][0].item()
                                - expected["rewards"]["controllers"]["b1"]), 0.001)
            self._voltages(info["executed_voltage_pu"][0], expected["bus_voltages_pu"], data.network.nodes)
            if observed is not None:
                self._voltages(after.voltage_pu[0], {key: val["v_before_pu"] for key, val in observed["buses"].items()},
                               data.network.nodes)

    def test_compact_terminals_preserve_meter_and_node_cost(self):
        case = load_case(ROOT / "data/switzerland/5bus/config.json")
        scope = {"b1": {"buses": ["bus_004_lv"], "weights": {"node_cost": 1}}}
        full = MicrogridEnv(case, num_envs=2, controllers=scope)
        compact = MicrogridEnv(case, num_envs=2, controllers=scope)
        meter = next(i for i, element in enumerate(case.network.elements)
                     if element.name.lower() == "transformer.t4")
        compact.select_observation_branches([meter])
        for env in (full, compact):
            env.reset(start_step=[15988, 15989], episode_steps=3)
        action = TensorAction(bess=torch.tensor([[[0.015, 0.006]], [[-0.015, -0.006]]], dtype=full.dtype))
        for _ in range(3):
            a, ar, ae, at, ai = full.step(action)
            b, br, be, bt, bi = compact.step(action, full_info=False)
            self.assertFalse(bt.any())
            torch.testing.assert_close((a.voltage_pu, ar, ae, at), (b.voltage_pu, br, be, bt))
            torch.testing.assert_close(a.branches.power_kva[:, [meter]], b.branches.power_kva)
            torch.testing.assert_close(a.branches.current_amps[:, [meter]], b.branches.current_amps)
            torch.testing.assert_close(ai["rewards"]["controllers"], bi["rewards"]["controllers"])

    def test_named_and_gym_adapters_keep_terminal_state(self):
        from gymnasium.utils.env_checker import check_env
        from powerflow_torch_environment.gym_adapter import GymAdapter

        env = MicrogridEnv(REFERENCE / "examples/case5")
        named = NamedEnvironment(env)
        observation, _ = named.reset(options={"episode_steps": 1})
        local = named.observe_controller("bus_004", {"bess": ["b1"]}, observation=observation,
                                         extra_features=("grid", "branches"))
        self.assertEqual(local["components"]["bess"]["b1"]["soc_before_frac"], 0.5)
        action = named.compose_actions(Action(bess={"b1": TotalAction(0.01)}), observation=observation)
        following, _, terminated, failed, info = named.step(action)
        self.assertIsNone(following)
        self.assertTrue(terminated)
        self.assertFalse(failed)
        self.assertGreater(info["terminal_observation"]["bess"]["b1"]["soc_before_frac"], 0.5)
        gym = GymAdapter(env, [("bess", "b1", "soc_before_frac")], [
            ("bess", "b1", None, (-0.04, 0.04), (-0.02, 0.02)),
        ])
        check_env(gym, skip_render_check=True)
        gym.reset(options={"episode_steps": 1})
        result, _, terminated, _, _ = gym.step(np.array([0.01, 0.0]))
        self.assertTrue(terminated)
        self.assertGreater(result[0], 0.5)

    def test_local_tariff_visibility_settlement_and_reset(self):
        with TemporaryDirectory() as directory:
            case = Path(directory) / "case5"
            shutil.copytree(REFERENCE / "examples/case5", case)
            path = case / "config.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            config["files"]["local_prices"] = "local.csv"
            path.write_text(json.dumps(config), encoding="utf-8")
            (case / "local.csv").write_text(
                "timestamp,kind,id,buy_price_per_kwh,sell_price_per_kwh,published_at\n"
                "2026-01-01 01:00,node,bus_004,0.4,0.2,2026-01-01 00:00\n"
                "2026-01-01 01:00,bess,b1,0.5,0.1,2026-01-01 01:00\n"
                "2026-01-01 02:00,bess,b1,0.6,,2026-01-01 01:00\n", encoding="utf-8")
            scope = {"local": {"buses": ["bus_004"], "devices": {"bess": ["b1"]},
                              "weights": {"node_cost": 1, "device_cost": 1},
                              "parameters": {"node_cost": {"price_source": "node"},
                                             "device_cost": {"price_source": "device"}}}}
            model = NamedEnvironment(MicrogridEnv(case, controllers=scope))
            ref = Reference(EnvironmentConfig(case, 1, reward_function=Reward(controllers=scope)))
            self.addCleanup(ref.close)
            options = {"current": ["feeder", "node", "device"], "future": ["feeder", "node", "device"]}
            model.reset(options={"start_step": 0, "episode_steps": 1})
            ref.reset()
            selection = {"bess": ["b1"]}

            def rates(env):
                return env.observe_controller("bus_004", selection, price_observation=options)["prices"]

            self.assertEqual(rates(ref), rates(model))
            action = Action(bess={"b1": TotalAction(0.01)}, pv={"pv1": TotalAction(0)})
            _, _, ended, failed, _ = model.step(action)
            self.assertTrue(failed)
            self.assertFalse(ended)
            self.assertEqual(model.env.observe().index.item(), 0)
            for env in (model, ref):
                env.reset(options={"start_step": 1, "episode_steps": 1})
                env.set_local_prices("bess", "b1", buy_price=0.9)
                env.set_local_prices("node", "bus_004", buy_price=0.7)
            self.assertEqual(rates(ref), rates(model))
            _, _, _, _, expected = ref.step(action)
            _, _, ended, failed, measured = model.step(action)
            self.assertTrue(ended)
            self.assertFalse(failed)
            self.assertLess(abs(measured["rewards"]["controllers"]["local"]
                                - expected["rewards"]["controllers"]["local"]), 0.001)
            model.reset(options={"start_step": 1, "episode_steps": 1})
            self.assertEqual(rates(model)["device"]["bess"]["b1"]["current"]["buy_price_per_kwh"], 0.5)


CASE_5BUS = ROOT / "data/switzerland/5bus/config.json"


@unittest.skipUnless(CASE_5BUS.is_file(), "5-bus case of the parent repository required")
class TerminalRewardTest(unittest.TestCase):
    """node_cost settled at a transformer terminal and branch_overload limited to one terminal."""

    def setUp(self):
        self.case = load_case(CASE_5BUS)
        self.t4 = next(i for i, element in enumerate(self.case.network.elements) if element.name.lower() == "transformer.t4")
        conductors = self.case.network.elements[self.t4].conductors
        self.lv = [conductors + j for j in range(3)]  # phase conductors of terminal 2 (LV side)

    def run_steps(self, scope, full_info):
        env = MicrogridEnv(self.case, num_envs=2, controllers=scope)
        env.reset(start_step=[15988, 15989], episode_steps=2)
        action = TensorAction(bess=torch.tensor([[[0.015, 0.006]], [[-0.015, -0.006]]], dtype=env.dtype))
        return [env.step(action, full_info=full_info) + (env,) for _ in range(2)]

    def test_meter_settles_the_terminal_import_and_matches_the_busbar_meter(self):
        meter = {"meter": "Transformer.t4", "terminal": 2}
        scope = {"meter": {"weights": {"node_cost": 1}, "parameters": {"node_cost": meter}},
                 "bus": {"buses": ["bus_004_lv"], "weights": {"node_cost": 1}, "parameters": {"node_cost": {"aggregate": True}}}}
        for full_info in (True, False):
            for observation, _, _, _, info, env in self.run_steps(scope, full_info):
                terms = info["rewards"]["terms"]
                torch.testing.assert_close(terms["meter"]["node_cost"], terms["bus"]["node_cost"])
                if full_info:
                    power = -info["branches"].power_kva[:, self.t4, self.lv, 0].sum(dim=-1)
                    rates = env.prices[observation.index - 1]
                    cost = power * torch.where(power > 0, rates[:, 0], rates[:, 1]) * env.dt
                    torch.testing.assert_close(terms["meter"]["node_cost"], -cost)

    def test_overload_at_one_terminal_sums_its_phases(self):
        scope = {"t4": {"branches": ["Transformer.t4"], "weights": {"branch_overload": 1},
                        "parameters": {"branch_overload": {"terminal": 2}}}}
        for _, _, _, _, info, _ in self.run_steps(scope, True):
            loading = info["branches"].current_amps[:, self.t4, self.lv].norm(dim=-1) / self.case.network.elements[self.t4].normal_amps[1]
            torch.testing.assert_close(info["rewards"]["terms"]["t4"]["branch_overload"], -(loading - 1).clamp_min(0).sum(dim=-1))

    def test_invalid_meter_and_terminal_are_rejected(self):
        for parameters in ({"node_cost": {"meter": "Transformer.none", "terminal": 2}},
                           {"node_cost": {"meter": "Transformer.t4", "terminal": 3}},
                           {"node_cost": {"meter": "Transformer.t4"}},
                           {"branch_overload": {"terminal": 0}}):
            term = next(iter(parameters))
            scope = {"x": {"branches": ["Transformer.t4"], "weights": {term: 1}, "parameters": parameters}}
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                MicrogridEnv(self.case, controllers=scope)
