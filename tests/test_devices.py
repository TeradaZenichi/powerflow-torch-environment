from dataclasses import asdict
import unittest

import torch

from powerflow_torch_environment.elements import BESS, PV
from powerflow_torch_environment.evse import EVSE, Session

try:
    from opendss_environment.elements import BESS as RefBESS, BESSConfig, PV as RefPV, PVConfig, PVRequest
    from opendss_environment.evse import EVSE as RefEVSE, EVSEConfig, EVSessionConfig, utc_timestamp
except ImportError:
    RefBESS = None


@unittest.skipUnless(RefBESS is not None, "Install the reference environment for device parity tests")
class DeviceParityTest(unittest.TestCase):
    def tensor(self, values):
        return torch.tensor(values, dtype=torch.float64)

    def test_bess_mixed_phase_dispatch_and_soc_boundaries(self):
        config = BESSConfig("battery", "bus", 100, 40, 45, 50, True, 2,
                            0.92, 0.94, 0.5, 0.1, 1, False, phases=tuple("abc"))
        model = BESS([asdict(config)], [[1, 1, 1]], device="cpu", dtype=torch.float64)
        start = (0.1, 0.112, 0.6, 0.999, 1)
        active = [[[-20, -12, -15]], [[-17, -32, 1]], [[10, -12, 8]], [[20, 30, -10]], [[10, 15, 1]]]
        reactive = [[[5, -4, 12]], [[20, 0, -4]], [[-12, 2, 2]], [[0, 10, -13]], [[1, 2, 3]]]
        point = model.operate(self.tensor(start)[:, None], self.tensor(active), self.tensor(reactive), 0.25)
        for index, soc in enumerate(start):
            battery = RefBESS(config)
            battery.soc = soc
            p, q = battery.operate_phases(dict(zip("abc", active[index][0])),
                                          dict(zip("abc", reactive[index][0])), 0.25)
            torch.testing.assert_close(point.active_kw[index, 0], self.tensor(list(p.values())))
            torch.testing.assert_close(point.reactive_kvar[index, 0], self.tensor(list(q.values())))
            self.assertAlmostEqual(point.soc[index, 0].item(), battery.soc, places=12)
            self.assertAlmostEqual(point.inverter_loss_kw[index, 0].item(),
                                   battery.array_inverter_loss_kw[-1], places=12)

    def test_pv_modes_night_losses_and_phase_ratings(self):
        modes = ["fixed_pf", "volt-var", "volt-watt", "volt-var-watt", "dispatch"]
        configs = [PVConfig(mode, "bus", 100, 105, 9, True, None, mode, mode != "volt-watt", 0.95)
                   for mode in modes]
        fractions = [1, 1, 1 / 3, 1, 1 / 3]
        model = PV([asdict(config) for config in configs], fractions, device="cpu", dtype=torch.float64)
        for voltage, available in [(0.93, 0), (0.95, 0.1), (1, 15), (1.075, 50), (1.12, 130)]:
            vector = lambda value: self.tensor([[value] * len(modes)])
            point = model.operating_point(vector(45), vector(-40), vector(available), vector(voltage))
            for index, (config, fraction) in enumerate(zip(configs, fractions)):
                expected = RefPV(config).operating_point(PVRequest(45, -40, available, voltage, fraction))
                self.assertAlmostEqual(point.generation_kw[0, index].item(), expected.generation_kw, places=12)
                self.assertAlmostEqual(point.reactive_kvar[0, index].item(), expected.q_injection_kvar, places=12)
                self.assertAlmostEqual(point.net_injection_kw[0, index].item(), expected.p_net_kw, places=12)

    def test_evse_asap_carry_in_and_controlled_v2g(self):
        configs = [EVSEConfig("a", "bus", 11, "asap", power_factor=0.92, loss_linear_kw=0.3),
                   EVSEConfig("b", "bus", 15, "controlled", v2g=True, soc_min_frac=0.2,
                              loss_quadratic_kw=0.5, standby_loss_kw=0.1)]
        arrival = utc_timestamp("2023-01-01 00:05Z")
        departure = utc_timestamp("2023-01-01 01:10Z")
        start = utc_timestamp("2023-01-01 00:00Z")
        end = utc_timestamp("2023-01-01 00:15Z")
        session = EVSessionConfig(1, arrival, departure, 0.5, 0.8, 60, 0.93, 18, 10)
        params = Session(*[self.tensor([[getattr(session, name)] * 2]) for name in (
            "arrival_soc", "target_soc", "capacity_kwh", "efficiency", "target_energy_kwh", "rated_power_kw"
        )])
        model = EVSE([asdict(config) for config in configs], device="cpu", dtype=torch.float64)
        p, q = self.tensor([[0, -8]]), self.tensor([[0, 12]])
        point = model.operate(params, params.arrival_soc, params.target_kwh, p, q, self.tensor([[1 / 6] * 2]))
        for index, config in enumerate(configs):
            ref = RefEVSE(config, [session])
            result = ref.operate(start, end, p[0, index].item(), q[0, index].item())
            self.assertAlmostEqual(point.soc[0, index].item(), ref.sessions[0].soc, places=12)
            self.assertAlmostEqual(point.remaining_kwh[0, index].item(), ref.sessions[0].remaining_kwh, places=12)
            self.assertAlmostEqual(point.reactive_kvarh[0, index].item() / 0.25,
                                   result["q_injection_total_kvar"], places=12)
            self.assertAlmostEqual(point.loss_kwh[0, index].item(), result["conversion_loss_kwh"], places=12)
            self.assertAlmostEqual(point.throughput_kwh[0, index].item(), ref.array_battery_throughput_kwh[0], places=12)
        carry = RefEVSE(configs[0], [session])
        carry.initialize(end)
        soc, remaining, charged = model.carry_in_asap(params, self.tensor([[1 / 6] * 2]))
        self.assertAlmostEqual(soc[0, 0].item(), carry.sessions[0].soc, places=12)
        self.assertAlmostEqual(remaining[0, 0].item(), carry.sessions[0].remaining_kwh, places=12)
        self.assertAlmostEqual(charged[0, 0].item(), carry.energy_before_episode_kwh, places=12)

    def test_evse_reading_of_a_full_car_is_its_standby_power(self):
        config = EVSEConfig("a", "bus", 7, "asap", power_factor=0.92)
        session = EVSessionConfig(1, utc_timestamp("2023-01-01 00:00Z"), utc_timestamp("2023-01-01 02:00Z"),
                                  0.5, 0.8, 60, 0.93, 18, 7)
        params = Session(*[self.tensor([[value]]) for value in (0.5, 0.8, 60, 0.93, 18, 7)])
        model, ref = EVSE([asdict(config)], device="cpu", dtype=torch.float64), RefEVSE(config, [session])
        zero, connected = self.tensor([[0]]), torch.tensor([[True]])
        for remaining, expected in ((0, 0), (0.002, 0.12), (0.5, 7), (18, 7)):
            ref.sessions[0].remaining_kwh = remaining
            p, q = model.preview(params, params.arrival_soc, self.tensor([[remaining]]), zero, zero, connected)
            self.assertAlmostEqual(p.item(), expected, places=12)
            reference = ref.preview_setpoint(utc_timestamp("2023-01-01 01:00Z"))
            self.assertAlmostEqual(p.item(), reference[0], places=12)
            self.assertAlmostEqual(q.item(), reference[1], places=12)
