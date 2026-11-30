from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from powerflow_torch_environment import Connection, Network, UnsupportedCircuitError, ZBusSolver, compile_dss

try:
    import opendssdirect
except ImportError:
    opendssdirect = None


class SolverTest(unittest.TestCase):
    def setUp(self):
        y = 1 / (1 + 0.5j)
        self.network = Network(
            ("source.1", "load.1"), np.array([1000, 1000]), 100,
            np.array([[y, -y], [-y, y]]), (0,), np.array([1000 + 0j]), (),
        )

    def test_constant_power_kcl_warm_start_and_independent_failures(self):
        for representation in ("split", "complex"):
            engine = ZBusSolver(self.network, [Connection("load.1")], representation=representation)
            power = torch.tensor([[[-60, -10]], [[np.nan, 1]], [[9000, 2000]], [[30, 2]]], dtype=torch.float64)
            state = engine.solve(power)
            self.assertEqual(state.converged.tolist(), [True, False, False, True])
            z = 1 + 0.5j
            for index in (0, 3):
                voltage = complex(*state.voltage_pu[index, 1]) * 1000
                s = complex(*power[index, 0]) * 1000
                self.assertLess(abs((voltage - 1000) / z - (s / voltage).conjugate()), 1e-8)
            warm = engine.solve(power[[0, 3]], initial_voltage_pu=state.voltage_pu[[0, 3]])
            self.assertEqual(warm.iterations.tolist(), [1, 1])

    def test_wide_phase_delta_stamps_equal_and_opposite_physical_currents(self):
        admittance = np.eye(2, dtype=complex)
        network = Network(("bus.1", "bus.2"), np.array([500, 1000]), 100, admittance,
                          (0, 1), np.array([500 + 0j, 0 + 1000j]), ())
        engine = ZBusSolver(network, [Connection("bus.1", "bus.2")])
        state = engine.solve(torch.tensor([[[20.0, 9.0]]], dtype=torch.float64))
        self.assertTrue(state.converged.item())
        expected = (np.array([250_000 + 0j, 1_000_000 + 0j]) - (20_000 + 9000j)
                    * np.array([500, -1000j]) / (500 - 1000j)) / 1000
        np.testing.assert_allclose(state.source_power_kva[0].numpy().view(complex).ravel(), expected)

    def _check_accelerator(self, device):
        power = torch.tensor([[[-30, -6]], [[12, 3]]], dtype=torch.float32)
        expected = ZBusSolver(self.network, [Connection("load.1")], dtype=power.dtype).solve(power)
        solver = ZBusSolver(self.network, [Connection("load.1")], device=device, dtype=power.dtype)
        actual = solver.solve(power.to(device))
        self.assertTrue(actual.converged.all())
        torch.testing.assert_close(actual.voltage_pu.cpu(), expected.voltage_pu, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_batch(self):
        self._check_accelerator("cuda")

    @unittest.skipUnless(torch.xpu.is_available(), "XPU unavailable")
    def test_xpu_batch(self):
        self._check_accelerator("xpu")

    @unittest.skipUnless(opendssdirect is not None, "Install the DSS extra")
    def test_mesh_and_explicit_unsupported_topology(self):
        with TemporaryDirectory() as tmp:
            master = Path(tmp) / "master.dss"
            command = """Clear
New Circuit.mesh phases=1 bus1=source.1 basekv=1 pu=1
New Line.a phases=1 bus1=source.1 bus2=left.1 r1=1 x1=0.2 c1=0
New Line.b phases=1 bus1=source.1 bus2=right.1 r1=2 x1=0.4 c1=0
New Line.c phases=1 bus1=left.1 bus2=right.1 r1=0.5 x1=0.3 c1=0
Set VoltageBases=[1]
CalcVoltageBases
"""
            master.write_text(command, encoding="utf-8")
            network = compile_dss(master, base_kva=100, single_phase_base_kv=1)
            solver = ZBusSolver(network, [Connection("right.1")])
            self.assertTrue(solver.solve(torch.tensor([[[-27.0, -3.0]]], dtype=torch.float64)).converged.item())
            master.write_text(command + "New Load.static bus1=left.1 phases=1 kv=1 kw=1",
                              encoding="utf-8")
            with self.assertRaisesRegex(UnsupportedCircuitError, "Load.static"):
                compile_dss(master, base_kva=100)
