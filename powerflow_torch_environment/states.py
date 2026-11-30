"""Tensor observations. The index identifies the absolute decision interval."""
from dataclasses import dataclass

import torch

from .diagnostics import TerminalMeasurements
from .evse import EVState


@dataclass(frozen=True)
class Observation:
    index: torch.Tensor
    active: torch.Tensor
    voltage_pu: torch.Tensor
    branches: TerminalMeasurements
    rates: torch.Tensor
    loads_pu: torch.Tensor
    bess_soc: torch.Tensor
    previous_bess_pu: torch.Tensor
    previous_pv_pu: torch.Tensor
    pv_available_pu: torch.Tensor
    ev_setpoint_pu: torch.Tensor
    ev_session: EVState


@dataclass(frozen=True)
class LocalObservation:
    index: torch.Tensor
    active: torch.Tensor
    voltage_pu: torch.Tensor
    terminal_power_pu: torch.Tensor
    terminal_loading_frac: torch.Tensor
    bess_soc: torch.Tensor
    previous_bess_pu: torch.Tensor
    rates: torch.Tensor
