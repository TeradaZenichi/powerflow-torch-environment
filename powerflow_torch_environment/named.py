"""Named, single-lane compatibility interface for controllers and debugging."""
from copy import deepcopy
from datetime import timedelta
import math

import torch

from .actions import TensorAction
from .tariffs import PRICE_FIELDS


_PHASES = {1: "a", 2: "b", 3: "c"}


def _power(value):
    if isinstance(value, bool):
        raise ValueError("Power values must be finite numbers")
    decimal = float(value)
    if not math.isfinite(decimal):
        raise ValueError("Power values must be finite numbers")
    return decimal


class NamedEnvironment:
    """Translate named device commands/observations outside the tensor loop."""

    def __init__(self, env):
        if env.num_envs != 1:
            raise ValueError("The named adapter requires one environment")
        self.env = env
        self.case = env.case
        self.dt = env.dt
        self.base_kva = env.base_kva
        self.groups = {kind: getattr(self.case, kind) for kind in ("bess", "pv", "evse")}
        self.nodes = self.case.network.nodes
        self.phase_count = len(self.case.network.slack_indices)

    def reset(self, *, seed=None, options=None):
        del seed  # The case and dispatch are deterministic.
        options = dict(options or {})
        if set(options) - {"start_step", "episode_steps"}:
            raise ValueError("The named adapter accepts start_step and episode_steps")
        observation, info = self.env.reset(**options)
        named = self._named(observation)
        return named, {"observation": deepcopy(named), "start_step": int(info["start_step"].item()),
                       "episode_steps": int(info["episode_steps"].item())}

    def _branches(self, branches):
        power = branches.power_kva[0].cpu().tolist()
        current = branches.current_amps[0].cpu()
        magnitudes = current.norm(dim=-1).tolist()
        angles = torch.rad2deg(torch.atan2(current[..., 1], current[..., 0])).tolist()
        rows = []
        for row, element in enumerate(self.case.network.elements):
            if not element.name.lower().startswith(("line.", "transformer.")):
                continue
            for col, node in enumerate(element.nodes):
                if node < 0:
                    continue
                bus, phase = self.nodes[node].rsplit(".", 1)
                if int(phase) not in _PHASES:
                    continue
                terminal = col // element.conductors
                rating = element.normal_amps[terminal]
                p, q = power[row][col]
                rows.append({"element": element.name, "terminal": terminal + 1, "bus": bus,
                             "phase": _PHASES[int(phase)], "p_flow_pu": p / self.base_kva,
                             "q_flow_pu": q / self.base_kva, "current_a": magnitudes[row][col],
                             "current_angle_deg": angles[row][col], "normal_current_a": rating,
                             "loading_pct": 100 * magnitudes[row][col] / rating if rating else None})
        return rows

    def _named(self, observation):
        voltage = observation.voltage_pu[0].cpu()
        magnitude = voltage.norm(dim=-1).tolist()
        angle = torch.rad2deg(torch.atan2(voltage[:, 1], voltage[:, 0])).tolist()
        buses = {}
        for index, label in enumerate(self.nodes):
            bus, phase = label.rsplit(".", 1)
            phase = _PHASES.get(int(phase))
            if phase is None:
                continue
            state = buses.setdefault(bus, {field: {} for field in
                                          ("v_before_pu", "angle_before_deg", "p_load_pu", "q_load_pu")})
            for field, value in zip(state, (magnitude[index], angle[index], 0.0, 0.0)):
                state[field][phase] = value
        for leg, (p, q) in zip(self.case.load_legs, observation.loads_pu[0].cpu().tolist()):
            bus, phase = leg.positive.rsplit(".", 1)
            phase = _PHASES[int(phase)]
            buses[bus]["p_load_pu"][phase] += p
            buses[bus]["q_load_pu"][phase] += q
        bess = {}
        prev_bess = observation.previous_bess_pu[0].cpu().tolist()
        for index, (item, soc) in enumerate(zip(self.case.bess, observation.bess_soc[0].cpu().tolist())):
            bess[item.id] = {
                "soc_before_frac": soc,
                "previous_p_pu": {_PHASES[p]: prev_bess[index][p - 1][0] for p in item.phases},
                "previous_q_pu": {_PHASES[p]: prev_bess[index][p - 1][1] for p in item.phases},
            }
        pv = {}
        offset = 0
        avail = observation.pv_available_pu[0].cpu().tolist()
        prev_pv = observation.previous_pv_pu[0].cpu().tolist()
        for item in self.case.pv:
            count = len(item.phases)
            indices = [offset + j for j in range(count)] if item.per_phase else [offset] * count
            scale = 1 if item.per_phase else count
            pv[item.id] = {
                "available_pu": {_PHASES[p]: avail[i] / scale for p, i in zip(item.phases, indices)},
                "previous_p_pu": {_PHASES[p]: prev_pv[i][0] / scale for p, i in zip(item.phases, indices)},
                "previous_q_pu": {_PHASES[p]: prev_pv[i][1] / scale for p, i in zip(item.phases, indices)},
            }
            offset += count if item.per_phase else 1
        evse = {}
        if self.case.evse:
            sessions = observation.ev_session
            schedule, model = self.env.schedule, self.env.evse
            ids = schedule.external_ids[sessions.session[0]].cpu().tolist()
            parameters = schedule.parameters_for(sessions.session)
            elapsed = schedule.elapsed[self.env._start]
            carry = (elapsed > 0) & (schedule.ids[self.env._start, 0] == sessions.session)
            target = parameters.target_soc[0].cpu().tolist()
            hours = (schedule.departure_h[sessions.session] - observation.index[:, None] * self.dt).clamp_min(0)
            charge = torch.where(sessions.remaining_kwh > 0, parameters.rated_kw.minimum(model.p_max), 0)
            discharge = ((sessions.soc - model.min_soc) * parameters.capacity_kwh * parameters.efficiency
                         / self.dt).clamp_min(0).minimum(parameters.rated_kw).minimum(model.discharge_max)
            bounds = torch.stack((charge, torch.where(model.v2g, discharge, 0)), dim=-1)[0].cpu().tolist()
            setpoint = observation.ev_setpoint_pu[0].cpu().tolist()
            info = self.case.config.get("ev", {}).get("session_information", "target_deadline")
            for i, (item, identifier, soc, remaining) in enumerate(zip(
                    self.case.evse, ids, sessions.soc[0].cpu().tolist(), sessions.remaining_kwh[0].cpu().tolist())):
                phases = tuple(_PHASES[p] for p in item.phases)
                base = len(phases) * self.base_kva
                rating = float(model.rating[i]) / base
                active = identifier != 0
                values = {
                    "controlled": item.config["control_mode"] == "controlled",
                    "v2g": item.config.get("v2g", False), "power_factor": item.config.get("power_factor", 1),
                    "connected": active, "session_id": identifier, "carry_in": bool(carry[0, i]),
                    "soc_before_frac": soc,
                    "power_bounds": {
                        "p_net_pu": {"min": dict.fromkeys(phases, -bounds[i][1] / base if active else 0),
                                     "max": dict.fromkeys(phases, bounds[i][0] / base if active else 0)},
                        "q_injection_pu": {"min": dict.fromkeys(phases, -rating),
                                           "max": dict.fromkeys(phases, rating)},
                    },
                    "previous_p_pu": dict.fromkeys(phases, setpoint[i][0] / len(phases)),
                    "previous_q_pu": dict.fromkeys(phases, setpoint[i][1] / len(phases)),
                }
                if info in {"target", "target_deadline"}:
                    values.update(remaining_energy_kwh=remaining, target_soc_frac=target[i] if active else 0)
                if info == "target_deadline":
                    values["time_to_departure_h"] = float(hours[0, i]) if active else 0
                evse[item.id] = values
        representation = self.case.config["network"].get("representation", "three_phase" if self.phase_count == 3
                                                         else "single_phase_equivalent")
        index = int(observation.index[0].item())
        buy, sell = observation.rates[0].cpu().tolist()
        phases = list(_PHASES.values())[:self.phase_count]
        result = {
            "observation_schema_version": 4, "units": "pu", "base": dict(self.case.config["base"]),
            "phase_power_base": "total_network", "phase_order": phases,
            "network": {"representation": representation, "phases": phases, "voltage_basis":
                        "line_to_neutral" if representation == "single_phase" else "line_to_line"},
            "timestamp": self.case.timestamps[index].isoformat(), "dt_h": self.dt,
            "buses": buses, "bess": bess, "pv": pv,
            "branches": self._branches(self.env._all_observation_branches(observation)),
            "grid": {"buy_price_per_kwh": buy, "sell_price_per_kwh": sell},
        }
        if evse:
            result["evse"] = evse
        return result

    def observe(self):
        observation = self.env.observe()
        if not observation.active[0]:
            raise RuntimeError("Reset the terminated or failed environment")
        return self._named(observation)

    def observe_controller(self, bus, observed_components, *, observation=None, extra_features=(),
                           price_observation=None):
        source = self.observe() if observation is None else observation
        if source.get("observation_schema_version") != 4 or source.get("base") != self.case.config["base"]:
            raise ValueError("Observation schema or bases do not match the environment")
        if set(extra_features) - {"branches", "grid"} or not any(observed_components.values()):
            raise ValueError("Select at least one component and valid extra features")
        selected = {}
        for kind, ids in observed_components.items():
            if len(set(ids)) != len(ids):
                raise ValueError("Observed IDs must be unique")
            devices = {item.id: item for item in self.groups[kind]}
            selected[kind] = {id_: {**deepcopy(source[kind][id_]), "bus": devices[id_].bus,
                                    "phases": [_PHASES[p] for p in devices[id_].phases]} for id_ in ids}
        result = {key: deepcopy(source[key]) for key in ("observation_schema_version", "units", "base", "network",
                                                         "phase_power_base", "phase_order", "timestamp", "dt_h")}
        result.update(controller_observation_schema_version=1,
                      controller={"bus": bus, "observed_components": {k: list(v) for k, v in selected.items()}},
                      bus=deepcopy(source["buses"][bus]), components=selected)
        if "branches" in extra_features:
            result["branches"] = []
            for row in source["branches"]:
                if row["bus"] == bus:
                    neighbor = next((item["bus"] for item in source["branches"]
                                     if item["element"] == row["element"] and item["terminal"] != row["terminal"]), None)
                    result["branches"].append(row | {"neighbor_bus": neighbor})
        if "grid" in extra_features:
            result["grid"] = deepcopy(source["grid"])
        if price_observation:
            if source["timestamp"] != self.observe()["timestamp"]:
                raise ValueError("Tariffs require the current decision interval")
            result["prices"] = self._prices(bus, observed_components, price_observation)
        return result

    def observe_local(self, kind, device_id, *, include=None, observation=None):
        sections = ("device", "bus") if include is None else tuple(include)
        if not sections or len(set(sections)) != len(sections) or set(sections) - {"device", "bus", "grid", "branches"}:
            raise ValueError("Select unique device, bus, grid or branch sections")
        item = next((device for device in self.groups[kind] if device.id == device_id), None)
        if item is None:
            raise ValueError(f"Unknown {kind} {device_id!r}")
        view = self.observe_controller(item.bus, {kind: [device_id]}, observation=observation,
                                       extra_features=set(sections).intersection({"branches", "grid"}))
        device = view.pop("components")[kind][device_id]
        view["controller"] = {"kind": kind, "id": device_id, "bus": item.bus, "phases": device.pop("phases")}
        del device["bus"]
        del view["controller_observation_schema_version"]
        view["local_observation_schema_version"] = 1
        if "device" in sections:
            view["device"] = device
        if "bus" not in sections:
            del view["bus"]
        return view

    def set_local_prices(self, kind, meter_id, *, buy_price=None, sell_price=None):
        self.env.set_local_prices(kind, meter_id, buy_price=buy_price, sell_price=sell_price)

    def _prices(self, bus, devices, options):
        current, future = options.get("current", ()), options.get("future", ())
        groups = set(current) | set(future)
        if groups - {"feeder", "node", "device"}:
            raise ValueError("Select feeder, node or device price observations")
        offsets = ()
        if future:
            minutes = options.get("resolution_minutes", 60)
            horizon = options.get("horizon_hours", 24) * 60
            ratio = minutes / (60 * self.dt)
            if minutes <= 0 or horizon <= 0 or horizon % minutes or not ratio.is_integer():
                raise ValueError("Price horizon and resolution must align with the intervals")
            offsets = [number * int(ratio) for number in range(1, int(horizon / minutes) + 1)]
        index = self.env.observe().index

        def readings(group, meter):
            def read(offset):
                rate = self.env.tariffs.rate(meter, index, offset)[0].cpu()
                return {field: float(value) if torch.isfinite(value) else None for field, value in zip(PRICE_FIELDS, rate)}

            value = {}
            if group in current:
                value["current"] = read(0)
            if group in future:
                value["future"] = [read(offset) for offset in offsets]
            return value

        prices = {kind: readings(kind, (kind, bus)) for kind in ("feeder", "node") if kind in groups}
        if "device" in groups:
            prices["device"] = {kind: {id_: readings("device", (kind, id_)) for id_ in ids}
                                for kind, ids in devices.items()}
        return prices

    def compose_actions(self, *commands, observation=None):
        """Combine partial named commands; unspecified devices use their defaults."""
        if observation is not None and observation["timestamp"] != self.observe()["timestamp"]:
            raise ValueError("Observation must describe the current interval")
        composed = {kind: {} for kind in self.groups}
        for command in commands:
            values = command.as_dict() if hasattr(command, "as_dict") else command
            if set(values) - self.groups.keys():
                raise ValueError("Unknown action group")
            for kind, group in values.items():
                if composed[kind].keys() & group.keys():
                    raise ValueError("Several commands address the same device")
                composed[kind].update(deepcopy(group))
        return composed

    def _tensor_action(self, action, observation):
        values = self.compose_actions(action)
        env = self.env
        bess, evse = env.zero_bess.clone(), env.zero_evse.clone()
        pv = torch.stack((observation.pv_available_pu, torch.zeros_like(observation.pv_available_pu)), dim=-1)
        offset = 0
        for kind, items in self.groups.items():
            if set(values[kind]) - {item.id for item in items}:
                raise ValueError(f"Unknown {kind} action IDs")
            field = "generation_pu" if kind == "pv" else "p_net_pu"
            for index, item in enumerate(items):
                count = len(item.phases)
                slots = count if item.per_phase else 1
                cmd = values[kind].get(item.id)
                if cmd is not None:
                    if set(cmd) - {field, "q_injection_pu", "mode"}:
                        raise ValueError(f"Unknown {kind} action fields")
                    p, q = cmd[field], cmd.get("q_injection_pu", 0.0)
                    phases = tuple(_PHASES[num] for num in item.phases)
                    mode = cmd.get("mode", "per_phase" if isinstance(p, dict) else "total")
                    if mode == "total":
                        pairs = [[_power(p) / count, _power(q) / count]] * count
                    elif mode == "per_phase" and kind != "evse" and isinstance(p, dict) and set(p) == set(phases):
                        if not isinstance(q, dict) and q == 0:
                            q = dict.fromkeys(phases, 0.0)
                        if not isinstance(q, dict) or set(q) != set(phases):
                            raise ValueError("Reactive phase keys must match the device")
                        pairs = [[_power(p[phase]), _power(q[phase])] for phase in phases]
                    else:
                        raise ValueError("Action phases must match the connected device")
                    tensor = torch.tensor(pairs, dtype=env.dtype, device=env.device)
                    if not item.per_phase and not torch.isclose(tensor, tensor[:1], rtol=1e-8, atol=1e-12).all():
                        raise ValueError("Unequal phase commands require per-phase dispatch")
                    if kind == "bess":
                        bess[0, index, [num - 1 for num in item.phases]] = tensor
                    elif kind == "evse":
                        evse[0, index] = tensor.sum(dim=0)
                    else:
                        pv[0, offset:offset + slots] = tensor if item.per_phase else tensor.sum(dim=0)
                if kind == "pv":
                    offset += slots
        return TensorAction(bess, pv, evse)

    def _executed_actions(self, before, info):
        output = {"bess": {}, "pv": {}}
        base = self.base_kva
        battery = info["executed_bess"]
        p, q = (battery.active_kw[0] / base).tolist(), (battery.reactive_kvar[0] / base).tolist()
        for row, item in enumerate(self.case.bess):
            output["bess"][item.id] = {
                "p_net_pu": {_PHASES[phase]: p[row][phase - 1] for phase in item.phases},
                "q_injection_pu": {_PHASES[phase]: q[row][phase - 1] for phase in item.phases},
                "p_net_total_pu": sum(p[row]), "q_injection_total_pu": sum(q[row]),
                "soc_before_frac": float(before.bess_soc[0, row]), "soc_after_frac": float(battery.soc[0, row]),
                "inverter_loss_pu": float(battery.inverter_loss_kw[0, row] / base),
            }
        point = info["executed_pv"]
        if point is not None:
            p = (point.generation_kw[0] / base).tolist()
            q = (point.reactive_kvar[0] / base).tolist()
            net = (point.net_injection_kw[0] / base).tolist()
            loss = (point.inverter_loss_kw[0] / base).tolist()
            available = before.pv_available_pu[0].tolist()
            offset = 0
            for item in self.case.pv:
                count = len(item.phases)
                slots = count if item.per_phase else 1
                span = range(offset, offset + slots)
                rows = span if item.per_phase else [offset] * count
                share = 1 if item.per_phase else count
                generated = sum(p[i] for i in span)
                inverter_loss = sum(loss[i] for i in span)
                available_total = sum(available[i] for i in span)
                output["pv"][item.id] = {
                    "generation_pu": {_PHASES[phase]: p[i] / share for phase, i in zip(item.phases, rows)},
                    "q_injection_pu": {_PHASES[phase]: q[i] / share for phase, i in zip(item.phases, rows)},
                    "generation_total_pu": generated, "q_injection_total_pu": sum(q[i] for i in span),
                    "p_injection_total_pu": sum(net[i] for i in span),
                    "inverter_loss_pu": inverter_loss,
                    "curtailment_pu": max(0, available_total - generated - inverter_loss),
                }
                offset += slots
        if self.case.evse:
            output["evse"] = {}
            ev = info["executed_evse"]
            for row, item in enumerate(self.case.evse):
                phases = [_PHASES[phase] for phase in item.phases]
                p, q = (ev.power_kva[0, row] / base).tolist()
                output["evse"][item.id] = {
                    "p_net_total_pu": p, "q_injection_total_pu": q,
                    "p_net_pu": dict.fromkeys(phases, p / len(phases)),
                    "q_injection_pu": dict.fromkeys(phases, q / len(phases)),
                    "energy_delivered_kwh": float(ev.charge_kwh[0, row]),
                    "energy_discharged_kwh": float(ev.discharge_kwh[0, row]),
                    "net_energy_kwh": float(ev.charge_kwh[0, row] - ev.discharge_kwh[0, row]),
                    "conversion_loss_kwh": float(ev.loss_kwh[0, row]),
                    "connected_fraction": float(ev.connected_fraction[0, row]),
                    "unmet_kwh": float(ev.unmet_kwh[0, row]),
                }
        return output

    def _reward_info(self, data, reward):
        terms, scopes = data["terms"], self.env.reward.terms
        controllers = {name: float(value[0]) for name, value in data["controllers"].items()}
        cost = float(data["cost"][0])
        values, prices = {}, {}
        for name, (spec, *_) in scopes.items():
            values[name], prices[name] = {}, {}
            for term, weight, scale, _ in spec:
                raw = float(terms[name][term][0])
                values[name][term] = {"raw": raw, "weight": weight, "scale": scale,
                                      "normalized": raw / scale, "contribution": weight * raw / scale}
                if weight and term in {"feeder_cost", "node_cost", "device_cost"}:
                    prices[name][term.removesuffix("_cost")] = -raw
        return {"global": reward, "cost": cost, "teacher": float(data["teacher"][0]),
                "controllers": controllers, "terms": values, "costs": {"feeder": -cost, "controllers": prices}}

    def step(self, action=None, *, full_info=True):
        before = self.env.observe()
        if not before.active[0]:
            raise RuntimeError("Reset the terminated or failed environment")
        requested = None if action is None else self._tensor_action(action, before)
        obs, reward, terminated, truncated, info = self.env.step(requested, full_info=full_info)
        ended, failed, value = bool(terminated[0]), bool(truncated[0]), float(reward[0])
        rewards = self._reward_info(info["rewards"], value)
        result = {"rewards": rewards}
        if full_info:
            terminal = self._named(obs) if ended else None
            index = int(before.index[0])
            timestamp = self.case.timestamps[index]
            if terminal is not None:
                terminal["timestamp"] = (timestamp + timedelta(hours=self.dt)).isoformat()
            p, q = (info["source_kva"][0] / self.base_kva).tolist()
            result.update(observation_before=self._named(before), branch_measurements=self._branches(info["branches"]),
                          timestamp=timestamp, interval_end=(timestamp + timedelta(hours=self.dt)).isoformat(),
                          reward=value, cost=-rewards["cost"], costs=rewards["costs"],
                          grid_p_pu=-p, grid_q_pu=q, grid_import_pu=max(p, 0), grid_export_pu=max(-p, 0),
                          terminal_observation=terminal, failed_transition=failed,
                          requested_action=(action.as_dict() if hasattr(action, "as_dict") else deepcopy(action)),
                          executed_action=self._executed_actions(before, info),
                          residual_pu=float(info["residual_pu"][0]))
        return (None if ended or failed else self._named(obs)), value, ended, failed, result

    def close(self):
        """Compatibility with single-environment consumers."""
