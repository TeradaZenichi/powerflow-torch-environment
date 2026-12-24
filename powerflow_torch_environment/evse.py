"""Batched EV session physics over an interval of connection."""
from dataclasses import dataclass
import math

import torch


METER_H = 1 / 60  # the pre-action EV reading is a one-minute average: a full car shows only its standby losses


@dataclass(frozen=True)
class Session:
    arrival_soc: torch.Tensor
    target_soc: torch.Tensor
    capacity_kwh: torch.Tensor
    efficiency: torch.Tensor
    target_kwh: torch.Tensor
    rated_kw: torch.Tensor


@dataclass(frozen=True)
class EVPoint:
    soc: torch.Tensor
    remaining_kwh: torch.Tensor
    charge_kwh: torch.Tensor
    discharge_kwh: torch.Tensor
    loss_kwh: torch.Tensor
    total_loss_kwh: torch.Tensor
    throughput_kwh: torch.Tensor
    reactive_kvarh: torch.Tensor


class EVSE:
    """Operate each overlapping session slot in chronological order."""

    def __init__(self, configs, *, device, dtype):
        def values(field, default=None):
            return torch.as_tensor([c.get(field, default) for c in configs], device=device, dtype=dtype)

        self.p_max = values("p_max_kw")
        self.tan_phi = torch.as_tensor([math.tan(math.acos(c.get("power_factor", 1)))
                                       for c in configs], device=device, dtype=dtype)
        self.rating = torch.as_tensor([
            c["p_max_kw"] / c.get("power_factor", 1) if c.get("s_max_kva") is None else c["s_max_kva"]
            for c in configs
        ], device=device, dtype=dtype)
        self.discharge_max = torch.as_tensor([
            c["p_max_kw"] if c.get("p_discharge_max_kw") is None else c["p_discharge_max_kw"] for c in configs
        ], device=device, dtype=dtype)
        self.controlled = torch.as_tensor([c["control_mode"] == "controlled" for c in configs],
                                          device=device, dtype=torch.bool)
        self.v2g = values("v2g", False).bool()
        self.min_soc = values("soc_min_frac", 0)
        self.standby = values("standby_loss_kw", 0)
        self.linear = values("loss_linear_kw", 0)
        self.quadratic = values("loss_quadratic_kw", 0)

    def _limit(self, p, q, rated_kw):
        discharge = torch.where(self.v2g, self.discharge_max, 0)
        p = p.clamp(-discharge, self.p_max).clamp(-rated_kw, rated_kw)
        q_limit = (self.rating.square() - p.square()).clamp_min(0).sqrt()
        return p, q.clamp(-q_limit, q_limit)

    def conversion_loss(self, p, q):
        loading = (torch.hypot(p, q) / self.rating).clamp_max(1)
        return self.standby + self.linear * loading + self.quadratic * loading.square()

    def preview(self, session, soc, remaining, command_kw, command_kvar, connected):
        command = torch.where(self.controlled, command_kw, self.p_max)
        allowed = torch.where(command >= 0, remaining > 0, self.v2g & (soc > self.min_soc))
        p = torch.where(allowed, command, 0).clamp(-self.discharge_max, self.p_max)
        p = p.clamp(-session.rated_kw, session.rated_kw)
        p = torch.minimum(p, remaining / METER_H)
        q = torch.where(self.controlled, command_kvar, -p * self.tan_phi)
        p, q = self._limit(p, q, session.rated_kw)
        return torch.where(connected, p, 0), torch.where(connected, q, 0)

    def operate(self, session, soc, remaining, command_kw, command_kvar, hours):
        p = torch.where(self.controlled, command_kw, self.p_max)
        q = torch.where(self.controlled, command_kvar, -p * self.tan_phi)
        p, q = self._limit(p, q, session.rated_kw)
        efficiency, capacity = session.efficiency, session.capacity_kwh
        charge_limit = ((session.target_soc - soc) * capacity / efficiency).clamp_min(0)
        charge = torch.minimum(torch.minimum((p * hours).clamp_min(0), remaining), charge_limit)
        discharge_limit = ((soc - self.min_soc) * capacity * efficiency).clamp_min(0)
        discharge = torch.minimum((-p * hours).clamp_min(0), discharge_limit)
        remaining_after_charge = remaining - charge
        remaining_after_charge = torch.where(remaining_after_charge < 1e-12, 0, remaining_after_charge)
        remaining = remaining_after_charge + discharge / efficiency.square()
        soc = torch.where(p >= 0, torch.minimum(session.target_soc, soc + charge * efficiency / capacity),
                          torch.maximum(self.min_soc, soc - discharge / (efficiency * capacity)))
        actual = (charge - discharge) / torch.where(hours > 0, hours, 1)
        q = torch.where(self.controlled, q, -actual * self.tan_phi)
        loss = torch.minimum(self.conversion_loss(actual, q) * hours, ((soc - self.min_soc) * capacity).clamp_min(0))
        soc = torch.maximum(self.min_soc, soc - loss / capacity)
        remaining = remaining + loss / efficiency
        throughput = charge * efficiency + discharge / efficiency + loss
        total_loss = loss + (1 - efficiency) * charge + (1 / efficiency - 1) * discharge
        return EVPoint(soc, remaining, charge, discharge, loss, total_loss, throughput, q * hours)

    def carry_in_asap(self, session, elapsed_h):
        """Reconstruct the reference reset state for a known ASAP session."""
        capacity, efficiency = session.capacity_kwh, session.efficiency
        p = torch.minimum(self.p_max, session.rated_kw)
        charge = torch.minimum(torch.minimum(p * elapsed_h, session.target_kwh),
                               ((session.target_soc - session.arrival_soc) * capacity / efficiency).clamp_min(0))
        remaining = session.target_kwh - charge
        remaining = torch.where(remaining < 1e-12, 0, remaining)
        soc = torch.minimum(session.target_soc, session.arrival_soc + efficiency * charge / capacity)
        actual = charge / torch.where(elapsed_h > 0, elapsed_h, 1)
        loss = torch.minimum(self.conversion_loss(actual, -actual * self.tan_phi) * elapsed_h,
                             ((soc - self.min_soc) * capacity).clamp_min(0))
        return torch.maximum(self.min_soc, soc - loss / capacity), remaining + loss / efficiency, charge


@dataclass(frozen=True)
class EVState:
    session: torch.Tensor
    soc: torch.Tensor
    remaining_kwh: torch.Tensor


@dataclass(frozen=True)
class EVDispatch:
    state: EVState
    power_kva: torch.Tensor
    charge_kwh: torch.Tensor
    discharge_kwh: torch.Tensor
    loss_kwh: torch.Tensor
    total_loss_kwh: torch.Tensor
    throughput_kwh: torch.Tensor
    unmet_kwh: torch.Tensor
    connected_fraction: torch.Tensor


class SessionSchedule:
    """Place the exogenous schedule on the simulation device once."""

    def __init__(self, schedule, *, device, dtype):
        self.ids = torch.as_tensor(schedule.ids, device=device)
        self.hours = torch.as_tensor(schedule.overlap_h, device=device, dtype=dtype)
        self.connected = torch.as_tensor(schedule.connected, device=device)
        self.elapsed = torch.as_tensor(schedule.elapsed_h, device=device, dtype=dtype)
        self.parameters = torch.as_tensor(schedule.parameters, device=device, dtype=dtype)
        self.external_ids = torch.as_tensor(schedule.external_ids, device=device)
        self.departs = torch.as_tensor(schedule.departs, device=device)
        self.departure_h = torch.as_tensor(schedule.departure_h, device=device, dtype=dtype)

    def parameters_for(self, ids):
        return Session(*self.parameters[ids].unbind(dim=-1))

    def start_state(self, indices, model, reset_mask):
        ids = torch.where(self.connected[indices], self.ids[indices, 0], 0)
        elapsed = self.elapsed[indices]
        carry = elapsed > 0
        if (reset_mask[:, None] & carry & model.controlled).any():
            raise ValueError("Cannot reset during a controlled EV session without prior actions")
        session = self.parameters_for(ids)
        soc, remaining, _ = model.carry_in_asap(session, elapsed)
        return EVState(ids, torch.where(carry, soc, session.arrival_soc),
                       torch.where(carry, remaining, session.target_kwh))

    def preview(self, indices, state, model, command):
        connected = self.connected[indices]
        ids = torch.where(connected, self.ids[indices, 0], 0)
        session = self.parameters_for(ids)
        present = (state.session == ids) & connected
        soc = torch.where(present, state.soc, session.arrival_soc)
        remaining = torch.where(present, state.remaining_kwh, session.target_kwh)
        p, q = model.preview(session, soc, remaining, *command.unbind(dim=-1), connected)
        return torch.stack((p, q), dim=-1), EVState(ids, soc, remaining)

    def interval_end(self, index, stop, state, dt_h):
        end = index + 1
        last = len(self.connected) - 1
        safe = end.clamp_max(last)
        scheduled = torch.where(self.connected[safe], self.ids[safe, 0], 0)
        held = torch.where(self.departure_h[state.session] > end[:, None] * dt_h, state.session, 0)
        ids = torch.where((end < stop)[:, None], scheduled, held)
        present = (state.session == ids) & (ids != 0)
        parameters = self.parameters_for(ids)
        soc = torch.where(present, state.soc, parameters.arrival_soc)
        return ids, soc, (self.departure_h[ids] - end[:, None] * dt_h).clamp_min(0), parameters

    def dispatch(self, indices, state, model, command, dt_h):
        ids, duration, departs = self.ids[indices], self.hours[indices], self.departs[indices]
        charge = discharge = loss = total_loss = throughput = reactive = unmet = torch.zeros_like(state.soc)
        for slot in range(ids.shape[1]):
            session_id, hours = ids[:, slot], duration[:, slot]
            session = self.parameters_for(session_id)
            same = state.session == session_id
            soc = torch.where(same, state.soc, session.arrival_soc)
            remaining = torch.where(same, state.remaining_kwh, session.target_kwh)
            point = model.operate(session, soc, remaining, *command.unbind(dim=-1), hours)
            valid = hours > 0
            state = EVState(torch.where(valid, session_id, state.session),
                            torch.where(valid, point.soc, state.soc),
                            torch.where(valid, point.remaining_kwh, state.remaining_kwh))
            charge = charge + point.charge_kwh
            discharge = discharge + point.discharge_kwh
            loss = loss + point.loss_kwh
            total_loss = total_loss + point.total_loss_kwh
            throughput = throughput + point.throughput_kwh
            reactive = reactive + point.reactive_kvarh
            unmet = unmet + torch.where(departs[:, slot], point.remaining_kwh, 0)
        power = torch.stack((charge - discharge, reactive), dim=-1) / dt_h
        connected_fraction = duration.sum(dim=1).div(dt_h).clamp_max(1)
        return EVDispatch(state, power, charge, discharge, loss, total_loss, throughput, unmet, connected_fraction)
