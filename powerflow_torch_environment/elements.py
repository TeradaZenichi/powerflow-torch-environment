"""Functional, batched BESS and PV operating points."""
from dataclasses import dataclass
import math

import torch


def _ratio_limit(limit, value):
    return torch.where(value > limit, limit / torch.where(value > 0, value, 1), 1)


@dataclass(frozen=True)
class BESSPoint:
    active_kw: torch.Tensor
    reactive_kvar: torch.Tensor
    soc: torch.Tensor
    inverter_loss_kw: torch.Tensor


class BESS:
    """Shared SoC per device, with simultaneous P/Q commands per phase."""

    def __init__(self, configs, phases, *, device, dtype):
        self.phases = torch.as_tensor(phases, device=device, dtype=torch.bool).reshape(len(configs), 3)

        def values(field):
            return torch.as_tensor([config[field] for config in configs], device=device, dtype=dtype)

        self.capacity = values("e_cap_kwh")
        self.charge_limit = values("p_charge_max_kw")
        self.discharge_limit = values("p_discharge_max_kw")
        count = self.phases.sum(dim=-1)
        self.rating = values("s_max_kva") / count
        self.q_loss = values("q_loss_rated_kw") / count
        self.reactive = values("reactive_control").bool()
        self.eta_charge = values("eta_charge")
        self.eta_discharge = values("eta_discharge")
        self.initial_soc = values("soc_init_frac")
        self.min_soc = values("soc_min_frac")
        self.max_soc = values("soc_max_frac")

    def operate(self, soc, active_kw, reactive_kvar, dt):
        """Apply simultaneous device/phase constraints without mutating SoC."""
        rating = self.rating[:, None]
        q = reactive_kvar.clamp(-rating, rating)
        q = torch.where(self.phases & self.reactive[:, None], q, 0)
        capability = (rating.square() - q.square()).clamp_min(0).sqrt()
        bounded = active_kw.clamp(-self.discharge_limit[:, None], self.charge_limit[:, None])
        p = torch.where(self.phases, bounded.clamp(-capability, capability), 0)
        charge, discharge = p.clamp_min(0), (-p).clamp_min(0)
        charge = charge * _ratio_limit(self.charge_limit, charge.sum(dim=-1))[..., None]
        discharge = discharge * _ratio_limit(self.discharge_limit, discharge.sum(dim=-1))[..., None]
        c, d = charge.sum(dim=-1), discharge.sum(dim=-1)

        above_min = (soc - self.min_soc) * self.capacity / dt
        loss = self.q_loss * (q / torch.where(rating > 0, rating, 1)).square().sum(dim=-1)
        available_loss = (above_min + self.eta_charge * c).clamp_min(0)
        q = q * _ratio_limit(available_loss, loss).sqrt()[..., None]
        loss = torch.minimum(loss, available_loss)
        available_discharge = ((above_min + self.eta_charge * c - loss) * self.eta_discharge).clamp_min(0)
        discharge = discharge * _ratio_limit(available_discharge, d)[..., None]
        d = torch.minimum(d, available_discharge)
        max_charge = (((self.max_soc - soc) * self.capacity / dt + d / self.eta_discharge + loss)
                      / self.eta_charge).clamp_min(0)
        charge = charge * _ratio_limit(max_charge, c)[..., None]
        c = torch.minimum(c, max_charge)
        change = (self.eta_charge * c - d / self.eta_discharge - loss) * dt / self.capacity
        return BESSPoint(charge - discharge, q, (soc + change).clamp(self.min_soc, self.max_soc), loss)


@dataclass(frozen=True)
class PVPoint:
    generation_kw: torch.Tensor
    reactive_kvar: torch.Tensor
    net_injection_kw: torch.Tensor
    inverter_loss_kw: torch.Tensor


class PV:
    """One coordinate for each aggregate inverter or independent phase leg."""

    def __init__(self, configs, capacity_fractions, *, device, dtype):
        def values(items):
            return torch.as_tensor(items, device=device, dtype=dtype)

        fraction = values(capacity_fractions)
        self.p_max = values([c["p_max_kw"] for c in configs]) * fraction
        self.rating = values([c["s_max_kva"] for c in configs]) * fraction
        self.q_loss = values([c["q_loss_rated_kw"] for c in configs]) * fraction
        self.night = values([c["night_var"] for c in configs]).bool()
        self.curtailable = values([c["curtailable"] for c in configs]).bool()
        self.fixed_pf = values([c["control"] == "fixed_pf" for c in configs]).bool()
        self.volt_var = values(["var" in c["control"] for c in configs]).bool()
        self.volt_watt = values(["watt" in c["control"] for c in configs]).bool()
        self.tan_phi = values([math.tan(math.acos(c["power_factor"])) for c in configs])
        self.has_voltage_control = any("volt" in c["control"] for c in configs)

    def operating_point(self, requested_kw, requested_kvar, available_kw, voltage_pu):
        available = available_kw.clamp_min(0).minimum(self.p_max)
        watt_fraction = ((1.10 - voltage_pu) / 0.04).clamp(0, 1)
        requested = torch.where(self.volt_watt, torch.minimum(requested_kw, available * watt_fraction), requested_kw)
        var_fraction = ((0.98 - voltage_pu) / 0.06).clamp(0, 1) - (
            (voltage_pu - 1.02) / 0.06
        ).clamp(0, 1)
        q = torch.where(self.volt_watt, 0, requested_kvar)
        q = torch.where(self.volt_var, 0.44 * self.rating * var_fraction, q)
        q = torch.where(self.fixed_pf, self.tan_phi * requested, q)
        q = torch.where((available > 0) | self.night, q.clamp(-self.rating, self.rating), 0)
        rating = torch.where(self.rating > 0, self.rating, 1)
        loss = self.q_loss * (q / rating).square()
        q = q * torch.where(available > 0, _ratio_limit(available, loss).sqrt(), 1)
        loss = self.q_loss * (q / rating).square()
        capability = (self.rating.square() - q.square()).clamp_min(0).sqrt()
        p_limit = torch.minimum(self.p_max, torch.minimum(capability, (available - loss).clamp_min(0)))
        generation = torch.where(self.curtailable, requested.clamp_min(0).minimum(p_limit), p_limit)
        return PVPoint(generation, q, generation - torch.where(available <= 0, loss, 0), loss)
