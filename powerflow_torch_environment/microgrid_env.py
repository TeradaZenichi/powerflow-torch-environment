"""Device-resident batch simulation with independent episode windows."""
from dataclasses import replace
from numbers import Integral

import torch

from .actions import prepare_action
from .data import CaseData, load_case
from .elements import BESS, PV
from .evse import EVSE, EVDispatch, EVState, Session, SessionSchedule
from .rewards import Reward
from .simulation import Simulation
from .states import LocalObservation, Observation
from .tariffs import Tariffs


def _select(mask, incoming, previous):
    return torch.where(mask.reshape(-1, *([1] * (incoming.ndim - 1))), incoming, previous)


class MicrogridEnv:
    """Batched tensor environment for a single topology and aligned case data.

    `reset` can replace selected lanes. `step` returns batched observation,
    reward, terminated, truncated and info. See `TensorAction` for P/Q layouts.
    """

    def __init__(self, case, *, num_envs=1, device="cpu", dtype=torch.float64,
                 controllers=None, global_objective="cost", teacher_profile=None, solver_options=None):
        if isinstance(num_envs, bool) or not isinstance(num_envs, Integral) or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.case = case if isinstance(case, CaseData) else load_case(case)
        self.num_envs, self.dtype = int(num_envs), dtype
        self.device = torch.empty((), device=device).device
        self.base_kva = self.case.network.base_kva
        self.steps = len(self.case.timestamps)
        self.dt = self.case.dt_h

        def values(items):
            return torch.as_tensor(items, dtype=dtype, device=self.device)

        self.loads = values(self.case.loads_kva)
        self.prices = values(self.case.prices)
        self.tariffs = Tariffs(self.case, self.prices, device=self.device, dtype=dtype, num_envs=num_envs)
        self.pv_available = values(self.case.pv_available_kw)
        self._last = torch.full((self.num_envs,), self.steps, dtype=torch.long, device=self.device)
        self.zero_bess = torch.zeros((self.num_envs, len(self.case.bess), 3, 2),
                                     dtype=dtype, device=self.device)
        self.zero_pv = values(0).expand(self.num_envs, self.pv_available.shape[1], 2)
        self.zero_evse = values(0).expand(self.num_envs, len(self.case.evse), 2)
        self.per_phase_bess = torch.as_tensor([item.per_phase for item in self.case.bess], device=self.device,
                                             dtype=torch.bool)[None, :, None, None]
        phases = [[phase in item.phases for phase in (1, 2, 3)] for item in self.case.bess]
        self.first_bess_phase = torch.as_tensor([item.phases[0] - 1 for item in self.case.bess],
                                                device=self.device, dtype=torch.long).reshape(1, -1, 1, 1)
        self.bess = BESS([item.config for item in self.case.bess], phases, device=self.device, dtype=dtype)
        pv_configs, capacity_fractions, self._pv_devices = [], [], []
        for index, item in enumerate(self.case.pv):
            slots = len(item.legs) if item.per_phase else 1
            pv_configs.extend([item.config] * slots)
            capacity_fractions.extend([1 / slots] * slots)
            self._pv_devices.extend([index] * slots)
        self._pv_devices = torch.as_tensor(self._pv_devices, device=self.device, dtype=torch.long)
        self._pv_ratings = values([item.config["s_max_kva"] for item in self.case.pv])
        self._bess_ratings = values([item.config["s_max_kva"] for item in self.case.bess])
        pv = PV(pv_configs, capacity_fractions, device=self.device, dtype=dtype)
        self.evse = EVSE([item.config for item in self.case.evse], device=self.device, dtype=dtype)
        schedule = self.case.ev_schedule
        self.schedule = SessionSchedule(schedule, device=self.device, dtype=dtype) if schedule is not None else None
        self.sim = Simulation(self.case, pv, device=self.device, dtype=dtype,
                              solver_options=solver_options or {})
        self.reward = Reward(self.case, self.sim.diagnostics, controllers, device=self.device, dtype=dtype,
                             global_objective=global_objective, teacher_profile=teacher_profile)
        self._observation = None
        self._local_views = self._prepare_local_views()
        self._observation_terminals = self.sim.diagnostics.terminals
        self._selected_observation_branches = False

    def select_observation_branches(self, element_indices):
        """Use the given branch indices, in order, in tensor observations."""
        if self._observation is not None:
            raise RuntimeError("Select observation branches before reset")
        self._observation_terminals = self.sim.diagnostics.terminal_view(list(element_indices))
        self._selected_observation_branches = True

    def _all_observation_branches(self, observation):
        if self._selected_observation_branches:
            return self.sim.diagnostics.terminals(observation.voltage_pu)
        return observation.branches

    def _prepare_local_views(self):
        views = {}
        for bus in self.sim.diagnostics.buses:
            nodes = tuple(index for index, node in enumerate(self.case.network.nodes)
                          if node.rsplit(".", 1)[0] == bus)
            terminals = [(row, col) for row, element in enumerate(self.case.network.elements)
                         for col, node in enumerate(element.nodes)
                         if node >= 0 and self.case.network.nodes[node].rsplit(".", 1)[0] == bus]
            rows, cols = self.sim._indices(terminals, self.device)
            views[bus] = (nodes, rows, cols)
        return views

    def _vector(self, value, dtype):
        tensor = torch.as_tensor(value, device=self.device)
        if (dtype == torch.bool and tensor.dtype != torch.bool
                or dtype == torch.long and (tensor.is_floating_point() or tensor.is_complex()
                                            or tensor.dtype == torch.bool)):
            raise ValueError("Expected a boolean mask or integer episode window")
        if tensor.ndim == 0:
            return tensor.to(dtype).expand(self.num_envs)
        if tensor.shape != (self.num_envs,):
            raise ValueError("Expected one value or one value per environment")
        return tensor.to(dtype)

    def _preview_ev(self, index, state, command):
        if self.schedule is None:
            return command, state
        return self.schedule.preview(index, state, self.evse, command)

    def _observe(self, index, active, voltage, soc, bess, pv, ev, ev_state):
        return Observation(index, active, voltage, self._observation_terminals(voltage), self.prices[index],
                           -self.loads[index] / self.base_kva, soc, bess / self.base_kva, pv / self.base_kva,
                           self.pv_available[index] / self.base_kva, ev / self.base_kva, ev_state)

    @torch.no_grad()
    def reset(self, *, start_step=0, episode_steps=None, mask=True, soc=None):
        selected = self._vector(mask, torch.bool)
        if self._observation is None and not selected.all():
            raise ValueError("The first reset must initialize all lanes")
        start = self._vector(start_step, torch.long)
        stop = self._last if episode_steps is None else start + self._vector(episode_steps, torch.long)
        invalid = selected & ((start < 0) | (stop <= start) | (stop > self.steps))
        if invalid.any():
            raise ValueError("Selected reset windows must be inside the case")
        if self._observation is not None:
            start = torch.where(selected, start, self._observation.index)
            stop = torch.where(selected, stop, self._stop)
        soc = self.bess.initial_soc.expand(self.num_envs, -1) if soc is None else soc
        zeros = self.zero_evse[..., 0]
        ev_state = (EVState(zeros.long(), zeros, zeros) if self.schedule is None
                    else self.schedule.start_state(start, self.evse, selected))
        ev_power, _ = self._preview_ev(start, ev_state, self.zero_evse)
        state, _ = self.sim.solve(self.loads[start], self.zero_bess, ev_power, self.zero_pv,
                                  self.pv_available[start], None, initial=True)
        if (selected & ~state.converged).any():
            raise RuntimeError("Pre-action power flow did not converge for at least one reset lane")
        if self._observation is None:
            active = selected
            voltage = state.voltage_pu
            bess, pv, ev_command = self.zero_bess, self.zero_pv, self.zero_evse
            self._start = start
            self._previous_ev_power = self.zero_evse
        else:
            old = self._observation
            active = selected | old.active
            voltage = _select(selected, state.voltage_pu, old.voltage_pu)
            soc = _select(selected, soc, old.bess_soc)
            bess = _select(selected, self.zero_bess, self._previous_bess)
            pv = _select(selected, self.zero_pv, self._previous_pv)
            ev_command = _select(selected, self.zero_evse, self._previous_ev_command)
            ev_state = EVState(*(_select(selected, getattr(ev_state, name), getattr(self._ev_state, name))
                                 for name in EVState.__dataclass_fields__))
            self._start = torch.where(selected, start, self._start)
            self._previous_ev_power = _select(selected, self.zero_evse, self._previous_ev_power)
        self._stop, self._ev_state = stop, ev_state
        self.tariffs.clear(selected)
        self._previous_bess, self._previous_pv, self._previous_ev_command = bess, pv, ev_command
        ev_power, ev_observed = self._preview_ev(start, ev_state, ev_command)
        self._observation = self._observe(start, active, voltage, soc, bess, pv, ev_power, ev_observed)
        return self._observation, {"start_step": start, "episode_steps": stop - start, "reset": selected}

    def observe(self):
        if self._observation is None:
            raise RuntimeError("Call reset() before observing")
        return self._observation

    def deactivate(self, lanes):
        """Stop selected lanes after an external rollout truncation."""
        if not lanes:
            return
        observation = self.observe()
        active = observation.active.clone()
        active[lanes] = False
        self._observation = replace(observation, active=active)

    @torch.no_grad()
    def set_local_prices(self, kind, meter_id, *, buy_price=None, sell_price=None, mask=True):
        selected = self._vector(mask, torch.bool)
        if (selected & ~self.observe().active).any():
            raise RuntimeError("A local price requires an active episode")
        self.tariffs.set((kind, meter_id), selected, buy_price, sell_price)

    def observe_local(self, bus, *, bess=()):
        """Select one bus and explicitly allowed BESS IDs."""
        observation = self.observe()
        bus = bus.lower()
        nodes, rows, cols = self._local_views[bus]
        ids = {item.id: index for index, item in enumerate(self.case.bess) if item.bus == bus}
        if len(set(bess)) != len(bess):
            raise ValueError("BESS selections must be unique")
        devices = [ids[name] for name in bess]
        branches = self._all_observation_branches(observation)
        rating = self.sim.diagnostics.ratings[rows, cols]
        return LocalObservation(
            observation.index, observation.active, observation.voltage_pu[:, nodes],
            branches.power_kva[:, rows, cols] / self.base_kva,
            branches.current_amps[:, rows, cols].norm(dim=-1) / rating,
            observation.bess_soc[:, devices], observation.previous_bess_pu[:, devices], observation.rates,
        )

    @torch.no_grad()
    def step(self, action=None, *, full_info=True):
        before = self.observe()
        index = before.index
        bess, pv, ev_command, valid = prepare_action(action, self, index)
        battery = self.bess.operate(before.bess_soc, *bess.unbind(dim=-1), self.dt)
        battery_power = torch.stack((battery.active_kw, battery.reactive_kvar), dim=-1)
        if self.schedule is None:
            zero = self.zero_evse[..., 0]
            ev = EVDispatch(self._ev_state, self.zero_evse, zero, zero, zero, zero, zero, zero, zero)
        else:
            ev = self.schedule.dispatch(index, self._ev_state, self.evse, ev_command, self.dt)
        executed, pv_point = self.sim.solve(self.loads[index], battery_power, ev.power_kva,
                                            pv, self.pv_available[index], before.voltage_pu)
        good = before.active & valid & executed.converged
        terminated = good & (index + 1 >= self._stop)
        remains = good & ~terminated
        # Inactive rows use the current profile and are masked from all commits.
        next_index = index + remains.long()
        ev_next, _ = self._preview_ev(next_index, ev.state, ev_command)
        held_pv = (self.zero_pv if pv_point is None else
                   torch.stack((pv_point.generation_kw, pv_point.reactive_kvar), dim=-1))
        # CPU can skip the second solve if the entire batch has finished. GPU
        # avoids a host synchronization at this point.
        if self.device.type == "cpu" and not remains.any():
            following = executed
        else:
            following, _ = self.sim.solve(self.loads[next_index], battery_power, ev_next, held_pv,
                                           self.pv_available[next_index], executed.voltage_pu)
        success = good & (~remains | following.converged)
        terminal = (self.sim.diagnostics.terminals(executed.voltage_pu)
                    if full_info or "branch_overload" in self.reward.enabled else None)
        prices = self.prices[index]
        charge = battery.active_kw.sum(dim=-1).clamp_min(0)  # net cell power: phase transfers use the DC link
        discharge = (-battery.active_kw.sum(dim=-1)).clamp_min(0)
        eta_c, eta_d = self.bess.eta_charge, self.bess.eta_discharge
        pv_net = self.zero_pv[..., 0] if pv_point is None else pv_point.net_injection_kw
        pv_loss = self.zero_pv[..., 0] if pv_point is None else pv_point.inverter_loss_kw
        measured_pv = self.zero_pv if pv_point is None else torch.stack((pv_net, pv_point.reactive_kvar), dim=-1)
        pv_by_id = prices.new_zeros((self.num_envs, len(self.case.pv)))
        bess_power = battery_power.sum(dim=2)
        devices, throughput, losses = {}, {}, {}
        if self.reward.terms:
            devices = {
                "bess": torch.stack((bess_power[..., 0], -bess_power[..., 1]), dim=-1),
                "evse": torch.stack((ev.power_kva[..., 0], -ev.power_kva[..., 1]), dim=-1),
                "pv": -prices.new_zeros((self.num_envs, len(self.case.pv), 2)).index_add(1, self._pv_devices, measured_pv),
            }
            throughput = {"bess": (eta_c * charge + discharge / eta_d + battery.inverter_loss_kw) * self.dt,
                          "evse": ev.throughput_kwh}
            losses = {"bess": ((1 - eta_c) * charge + (1 / eta_d - 1) * discharge + battery.inverter_loss_kw) * self.dt,
                      "evse": ev.total_loss_kwh, "pv": pv_by_id.index_add(1, self._pv_devices, pv_loss) * self.dt}
        metrics = {"battery_ac_kw": (charge + discharge).sum(dim=-1), "soc": battery.soc, "stop": self._stop,
                   "start": self._start, "ev_unmet": ev.unmet_kwh, "evse": self.evse}
        enabled = self.reward.enabled
        if enabled.intersection({"curtailment", "self_consumption"}):
            generation = self.zero_pv[..., 0] if pv_point is None else pv_point.generation_kw
            curtailed = pv_by_id.index_add(1, self._pv_devices, self.pv_available[index] - generation - pv_loss)
            metrics["curtailment"] = curtailed.clamp_min(0) * self.dt
        if enabled.intersection({"soc_reserve", "soc_target", "ev_infeasibility"}):
            if self.schedule is None:
                zero = self.zero_evse[..., 0]
                metrics["ev_end"] = (zero.long(), zero, zero, Session(*([zero] * 6)))
            else:
                metrics["ev_end"] = self.schedule.interval_end(index, self._stop, ev.state, self.dt)
        if "action_variation" in enabled:
            metrics["variation"] = {
                "bess": (battery_power - self._previous_bess).norm(dim=-1).sum(dim=-1) / self._bess_ratings,
                "pv": pv_by_id.index_add(1, self._pv_devices,
                                         (measured_pv - self._previous_pv).norm(dim=-1)) / self._pv_ratings,
                "evse": (ev.power_kva - self._previous_ev_power).norm(dim=-1) / self.evse.rating,
            }
        reward = self.reward.evaluate(executed.source_kva, prices, terminal, self.sim.diagnostics,
                                      executed.voltage_pu, devices, throughput, losses, self.tariffs, index, metrics)
        success = success & torch.isfinite(reward.global_value)
        for item in reward.controllers.values():
            success = success & torch.isfinite(item)
        terminated = terminated & success
        active = remains & success
        truncated = before.active & ~success
        self.tariffs.clear(success)
        value = torch.where(success, reward.global_value, 0)
        local_rewards = {name: torch.where(success, result, 0) for name, result in reward.controllers.items()}

        self._previous_bess = _select(success, battery_power, self._previous_bess)
        self._previous_pv = _select(success, measured_pv, self._previous_pv)
        self._previous_ev_command = _select(success, ev_command, self._previous_ev_command)
        self._previous_ev_power = _select(success, ev.power_kva, self._previous_ev_power)
        self._ev_state = EVState(*(_select(success, getattr(ev.state, name), getattr(self._ev_state, name))
                                  for name in EVState.__dataclass_fields__))
        next_index = torch.where(active, next_index, index)
        soc = _select(success, battery.soc, before.bess_soc)
        next_voltage = _select(active, following.voltage_pu, executed.voltage_pu)
        voltage = _select(success, next_voltage, before.voltage_pu)
        ev_preview, ev_state = self._preview_ev(next_index, self._ev_state, self._previous_ev_command)
        self._observation = self._observe(next_index, active, voltage, soc, self._previous_bess,
                                          self._previous_pv, ev_preview, ev_state)
        info = {"rewards": {"global": value, "controllers": local_rewards,
                            "cost": torch.where(success, reward.cost_value, 0),
                            "teacher": torch.where(success, reward.teacher_value, 0), "terms": reward.terms}}
        if full_info:
            magnitude = executed.voltage_pu.norm(dim=-1)
            limits = self.case.config.get("voltage_limits", {})
            loading = self.sim.diagnostics.loading_fraction(terminal)
            grid = self.case.config.get("grid", {})
            p, q = executed.source_kva.unbind(dim=-1)
            info.update(
                observation_before=before, executed_voltage_pu=executed.voltage_pu, requested_action=action,
                source_kva=executed.source_kva, residual_pu=executed.residual_pu,
                next_residual_pu=following.residual_pu, valid_action=valid,
                executed_bess=battery, executed_pv=pv_point, executed_evse=ev, branches=terminal,
                diagnostics={
                    "voltage_excess_pu": (limits.get("v_min_pu", 0.95) - magnitude).clamp_min(0)
                    + (magnitude - limits.get("v_max_pu", 1.05)).clamp_min(0),
                    "branch_loading_frac": loading,
                    "vuf_pct": self.sim.diagnostics.voltage_unbalance_pct(executed.voltage_pu),
                    "grid_excess_pu": torch.stack((
                        (p - grid.get("p_import_max_kw", float("inf"))).clamp_min(0),
                        (-p - grid.get("p_export_max_kw", float("inf"))).clamp_min(0),
                        (q.abs() - grid.get("q_max_kvar", float("inf"))).clamp_min(0),
                    ), dim=-1) / self.base_kva,
                },
            )
        return self._observation, value, terminated, truncated, info
