"""Energy settlement using reference meter scopes and sign conventions."""
from dataclasses import dataclass
import math

import pandas as pd
import torch


def _settle(import_kw, rates):
    buy, sell = rates[..., 0], rates[..., 1]
    if rates.ndim == 2:
        buy, sell = buy[:, None], sell[:, None]
    return torch.where(import_kw == 0, 0, import_kw * torch.where(import_kw > 0, buy, sell))


@dataclass(frozen=True)
class RewardResult:
    global_value: torch.Tensor
    controllers: dict[str, torch.Tensor]
    terms: dict[str, dict[str, torch.Tensor]]
    cost_value: torch.Tensor
    teacher_value: torch.Tensor


class Reward:
    """Reference reward terms compiled into fixed scopes for batch evaluation."""

    def __init__(self, case, diagnostics, controllers=None, *, device, dtype,
                 global_objective="cost", teacher_profile=None):
        self.dt = case.dt_h
        default_epsilon = {"single_phase_socp": 0, "single_phase_active": 1e-6, "three_phase_ivr": 1e-8}
        profile = teacher_profile or {}
        self.formulation = profile.get("formulation", "single_phase_socp")
        if set(profile) - {"formulation", "feed_in_ratio", "tie_break_penalty"} or self.formulation not in default_epsilon:
            raise ValueError("Invalid teacher reward profile")
        self.ratio = profile.get("feed_in_ratio", case.config.get("grid", {}).get("feed_in_tariff_ratio", 1.0))
        self.epsilon = profile.get("tie_break_penalty", default_epsilon[self.formulation])
        if (global_objective not in {"cost", "teacher"}
                or any(not math.isfinite(number) or number < 0 for number in (self.ratio, self.epsilon))
                or self.formulation == "single_phase_socp" and self.epsilon):
            raise ValueError("Invalid global reward objective")
        self.global_objective = global_objective
        source = case.config.get("grid", {}).get("bus")
        self.source = diagnostics.buses.index(source.lower()) if source else None
        groups = {"bess": case.bess, "pv": case.pv, "evse": case.evse}
        by_kind = {kind: {item.id: index for index, item in enumerate(items)} for kind, items in groups.items()}
        allowed = {
            "feeder_cost": set(), "node_cost": {"buy_price", "sell_price", "price_source", "aggregate", "meter", "terminal"},
            "device_cost": {"buy_price", "sell_price", "price_source", "throughput_price", "service_payment"},
            "energy_cost": {"buy_price", "sell_price"}, "import": set(), "reactive": set(),
            "power_violation": {"import_limit_kw", "export_limit_kw"},
            "tracking": {"p_reference_kw", "q_reference_kvar"}, "voltage_deviation": {"reference"},
            "voltage": {"v_min", "v_max"}, "unbalance": {"maximum_pct"}, "branch_overload": {"terminal"},
            "curtailment": set(), "self_consumption": {"solar_export_kwh"}, "losses": set(),
            "throughput": set(), "soc_reserve": {"minimum", "maximum"}, "soc_target": {"target", "at_step"},
            "ev_unmet": set(), "ev_infeasibility": {"available_charge_kw"}, "action_variation": set(),
            "service": {"p_reference_kw", "q_reference_kvar", "p_rate", "q_rate", "valid_until"},
        }
        self.terms = {}
        self.enabled = set()
        measured_buses = set()
        nodes = case.network.nodes
        for name, spec in (controllers or {}).items():
            if set(spec) - {"buses", "devices", "branches", "weights", "scales", "parameters"}:
                raise ValueError(f"Unsupported reward scope for {name}")
            weights = spec.get("weights", {})
            if (set(weights) | set(spec.get("parameters", {})) | set(spec.get("scales", {}))) - allowed.keys():
                raise ValueError(f"Unsupported tensor reward term in {name}")
            buses = spec.get("buses", ())
            selected = spec.get("devices", {})
            if set(selected) - groups.keys() or len(set(buses)) != len(buses):
                raise ValueError("Invalid reward scope")
            node_indices = [index for index, node in enumerate(nodes) if node.rsplit(".", 1)[0] in buses]
            bus_indices = [diagnostics.buses.index(bus) for bus in buses]
            vuf_indices = [diagnostics.three_phase_buses.index(bus) for bus in buses if bus in diagnostics.three_phase_buses]
            devices = {kind: [by_kind[kind][id_] for id_ in desired] for kind, desired in selected.items()}
            meters = {
                "node_cost": tuple(("node", bus) for bus in buses),
                "device_node": tuple(("node", groups[kind][index].bus) for kind, indices in devices.items()
                                     for index in indices),
                "device_cost": tuple((kind, groups[kind][index].id) for kind, indices in devices.items()
                                     for index in indices),
            }
            if any(len(set(indices)) != len(indices) for indices in devices.values()):
                raise ValueError("Reward devices must be unique")
            terms = []
            for term, weight in weights.items():
                scale = spec.get("scales", {}).get(term, 1)
                parameters = dict(spec.get("parameters", {}).get(term, {}))
                price_sources = {"feeder", "node", "device"} if term == "device_cost" else {"feeder", "node"}
                if (not math.isfinite(weight) or weight < 0 or not math.isfinite(scale) or scale <= 0
                        or set(parameters) - allowed[term]
                        or parameters.get("price_source", "feeder") not in price_sources):
                    raise ValueError(f"Invalid or unsupported reward parameters for {term}")
                for key, item in parameters.items():
                    if key not in {"price_source", "valid_until", "available_charge_kw", "meter"} and item is not None and not math.isfinite(item):
                        raise ValueError(f"Nonfinite reward parameter {key}")
                if (term == "voltage" and not 0 < parameters.get("v_min", 0.95) <= parameters.get("v_max", 1.05)
                        or term == "unbalance" and parameters.get("maximum_pct", 0) < 0
                        or term == "device_cost" and parameters.get("throughput_price", 0) < 0):
                    raise ValueError(f"Invalid reward bounds for {term}")
                if term == "node_cost" and {"meter", "terminal"} & set(parameters):
                    parameters |= self._meter(case, diagnostics, parameters, buses, device)
                if weight and term in {"node_cost", "voltage_deviation", "voltage", "unbalance"} and not (
                        buses or "meter_row" in parameters):
                    raise ValueError(f"{term} requires a bus scope")
                if weight and term == "unbalance" and len(vuf_indices) != len(bus_indices):
                    raise ValueError("unbalance requires three phases at each selected bus")
                if weight and term in {"device_cost", "energy_cost", "throughput", "losses", "curtailment",
                                       "self_consumption", "soc_reserve", "soc_target", "ev_unmet",
                                       "ev_infeasibility", "action_variation"} and not any(devices.values()):
                    raise ValueError(f"{term} requires a device scope")
                if weight:
                    self.enabled.add(term)
                    if term in {"import", "reactive", "tracking", "power_violation", "service"} and not (
                        any(devices.values()) or buses
                    ):
                        raise ValueError(f"{term} requires a device or bus scope")
                    if term == "power_violation" and (set(parameters) != allowed[term] or min(parameters.values()) < 0):
                        raise ValueError("Power violation requires nonnegative import and export limits")
                    if term == "self_consumption" and not 0 <= parameters.get("solar_export_kwh", -1):
                        raise ValueError("Self-consumption requires accounted solar_export_kwh")
                    if term == "soc_reserve" and not 0 <= parameters.get("minimum", 0) <= parameters.get("maximum", 1) <= 1:
                        raise ValueError("Invalid SoC reserve bounds")
                    if term == "soc_target":
                        at = parameters.get("at_step")
                        if not 0 <= parameters.get("target", 0.5) <= 1 or (at is not None and (int(at) != at or at < 1)):
                            raise ValueError("Invalid SoC target or at_step")
                    if term == "service":
                        if min(parameters.get("p_rate", 0), parameters.get("q_rate", 0)) < 0:
                            raise ValueError("Service rates must be nonnegative")
                        until = parameters.get("valid_until")
                        if until is not None:
                            until = pd.to_datetime(until, utc=True)
                            remaining = ((until - case.timestamps).total_seconds().to_numpy() / 3600).clip(0, self.dt)
                            parameters["hours"] = torch.as_tensor(remaining, dtype=dtype, device=device)
                    if term == "ev_infeasibility" and parameters.get("available_charge_kw") is not None:
                        limit = parameters["available_charge_kw"]
                        if isinstance(limit, dict):
                            limit = [limit[item.id] if index in devices.get("evse", ()) else float("inf")
                                     for index, item in enumerate(case.evse)]
                        else:
                            limit = [limit] * len(case.evse)
                        if any(value < 0 or math.isnan(value) for value in limit):
                            raise ValueError("available_charge_kw must be nonnegative")
                        parameters["charge_limit"] = torch.as_tensor(limit, dtype=dtype, device=device)
                terms.append((term, weight, scale, parameters))
            indices = tuple(torch.as_tensor(items, device=device, dtype=torch.long)
                            for items in (node_indices, bus_indices, vuf_indices))
            branch_scope = self._branch_scope(case, buses, spec.get("branches", ()), weights.get("branch_overload", 0),
                                             device, spec.get("parameters", {}).get("branch_overload", {}).get("terminal"))
            self.terms[name] = (terms, indices, devices, meters, branch_scope)
            power_terms = {"import", "reactive", "tracking", "power_violation", "service"}
            if any(weight and (term == "node_cost" or (not any(devices.values()) and term in power_terms))
                   for term, weight, _, _ in terms):
                measured_buses.update(bus_indices)
        self._bus_import = diagnostics.bus_import_view(sorted(measured_buses)) if measured_buses else None

    @staticmethod
    def _meter(case, diagnostics, parameters, buses, device):
        """Row, phase conductors and a one-element measurement of the terminal that settles node_cost."""
        elements = case.network.elements
        names = [element.name.lower() for element in elements]
        name, terminal = str(parameters.get("meter", "")).lower(), parameters.get("terminal")
        if name not in names or not name.startswith(("line.", "transformer.")) or terminal is None or int(terminal) != terminal:
            raise ValueError("node_cost meter requires a line or transformer and an integer terminal")
        row = names.index(name)
        element = elements[row]
        if not 1 <= terminal <= len(element.buses):
            raise ValueError("node_cost meter terminal does not exist")
        columns = [position for position in range((terminal - 1) * element.conductors, terminal * element.conductors)
                   if element.nodes[position] >= 0
                   and case.network.nodes[element.nodes[position]].rsplit(".", 1)[1] in {"1", "2", "3"}]
        if not columns or (parameters.get("price_source", "feeder") != "feeder" and not buses):
            raise ValueError("node_cost meter needs phase conductors, and a bus scope for a local price")
        return {"meter_row": row, "meter_columns": torch.as_tensor(columns, device=device),
                "measure": diagnostics.terminal_view([row])}

    @staticmethod
    def _branch_scope(case, buses, branches, weight, device, terminal=None):
        named = {branch.name for branch in case.network.elements
                 if branch.name.lower().startswith(("line.", "transformer."))}
        if len(set(branches)) != len(branches) or set(branches) - named:
            raise ValueError("Unknown or repeated reward branch")
        if terminal is not None and (int(terminal) != terminal or terminal < 1):
            raise ValueError("branch_overload terminal must be a positive integer")
        if not weight:
            return None
        if not (buses or branches):
            raise ValueError("branch_overload requires a branch or bus scope")
        selected, groups = [], {}
        for row, branch in enumerate(case.network.elements):
            if branch.name not in named or (branches and branch.name not in branches):
                continue
            for col, node in enumerate(branch.nodes):
                if node < 0:
                    continue
                bus, phase = case.network.nodes[node].rsplit(".", 1)
                if (phase not in {"1", "2", "3"} or (not branches and bus not in buses)
                        or terminal is not None and col // branch.conductors != terminal - 1):
                    continue
                if branch.normal_amps[col // branch.conductors] is None:
                    raise ValueError("Selected branch has no current rating")
                key = (row, phase)
                group = groups.setdefault(key, len(groups))
                selected.append((row, col, group))
        if terminal is not None and not selected:
            raise ValueError("branch_overload terminal selects no conductor")
        ids = torch.as_tensor(selected, dtype=torch.long, device=device).reshape(-1, 3)
        return (*ids.unbind(dim=-1), len(groups))

    def evaluate(self, source_kva, rates, terminal, diagnostics, voltage, device_power, throughput, losses,
                 tariffs, index, metrics):
        p_grid = source_kva[:, 0]
        cost = -_settle(p_grid[:, None], rates).squeeze(-1) * self.dt
        p_cost = -rates[:, 0] * (p_grid.clamp_min(0) - self.ratio * (-p_grid).clamp_min(0)) * self.dt
        tie_break = metrics["battery_ac_kw"]
        if self.formulation == "single_phase_active":
            tie_break = tie_break + p_grid.abs()
        teacher = p_cost - self.epsilon * self.dt * tie_break
        global_value = cost if self.global_objective == "cost" else teacher
        if not self.terms:
            return RewardResult(global_value, {}, {}, cost, teacher)
        if terminal is not None:
            bus_power = diagnostics.bus_import_kva(terminal)
        elif self._bus_import is not None:
            bus_power = self._bus_import(voltage)
        else:
            bus_power = voltage.new_zeros((len(voltage), len(diagnostics.buses), 2))
        node_power = bus_power[..., 0].clone()
        if self.source is not None:
            node_power[:, self.source] += p_grid
        magnitude = voltage.norm(dim=-1)
        vuf = diagnostics.voltage_unbalance_pct(voltage) if "unbalance" in self.enabled else None
        loading = diagnostics.loading_fraction(terminal) if "branch_overload" in self.enabled else None
        results, contributions = {}, {}
        for name, (terms, (nodes, buses, phase_buses), devices, meters, branch_scope) in self.terms.items():
            selected_power = torch.cat([device_power[kind][:, ids] for kind, ids in devices.items()],
                                       dim=1) if devices else bus_power[:, :0]
            p, q = (selected_power.sum(dim=1) if any(devices.values()) else bus_power[:, buses].sum(dim=1)).unbind(dim=-1)
            wear = sum((throughput[kind][:, indices].sum(dim=-1) for kind, indices in devices.items()
                        if kind in throughput), torch.zeros_like(global_value))
            value = torch.zeros_like(global_value)
            contributions[name] = {}
            for term, weight, scale, parameters in terms:
                if not weight:
                    contributions[name][term] = torch.zeros_like(value)
                    continue
                if term == "feeder_cost":
                    raw = cost
                elif term in {"node_cost", "device_cost", "energy_cost"}:
                    active = {"node_cost": node_power[:, buses], "device_cost": selected_power[..., 0],
                              "energy_cost": p[:, None]}[term]
                    aggregate = term == "node_cost" and (parameters.get("aggregate") or "meter_row" in parameters)
                    if term == "node_cost" and "meter_row" in parameters:  # import at one branch terminal
                        flows = (terminal.power_kva[:, parameters["meter_row"]] if terminal is not None
                                 else parameters["measure"](voltage).power_kva[:, 0])
                        active = -flows[:, parameters["meter_columns"], 0].sum(dim=-1, keepdim=True)
                    elif aggregate:
                        active = active.sum(dim=-1, keepdim=True)
                    source = parameters.get("price_source", "feeder")
                    if source == "feeder":
                        settlement_rates = rates
                    else:
                        key = "device_node" if term == "device_cost" and source == "node" else term
                        selected_meters = meters[key][:1] if aggregate else meters[key]
                        settlement_rates = torch.stack([tariffs.rate(meter, index) for meter in selected_meters], dim=1)
                    buy, sell = settlement_rates.unbind(dim=-1)
                    if parameters.get("buy_price") is not None:
                        buy = torch.full_like(buy, parameters["buy_price"])
                    if parameters.get("sell_price") is not None:
                        sell = torch.full_like(sell, parameters["sell_price"])
                    raw = -_settle(active, torch.stack((buy, sell), dim=-1)).sum(dim=-1) * self.dt
                    if term == "device_cost":
                        raw = raw - parameters.get("throughput_price", 0) * wear + parameters.get("service_payment", 0)
                elif term == "throughput":
                    raw = -wear
                elif term == "voltage_deviation":
                    raw = -(magnitude[:, nodes] - parameters.get("reference", 1)).abs().sum(dim=-1)
                elif term == "voltage":
                    selected = magnitude[:, nodes]
                    raw = -((parameters.get("v_min", 0.95) - selected).clamp_min(0)
                            + (selected - parameters.get("v_max", 1.05)).clamp_min(0)).sum(dim=-1)
                elif term == "unbalance":
                    raw = -(vuf[:, phase_buses] - parameters.get("maximum_pct", 0)).clamp_min(0).sum(dim=-1)
                elif term == "losses":
                    raw = -sum((losses[kind][:, indices].sum(dim=-1) for kind, indices in devices.items()),
                               torch.zeros_like(value))
                elif term == "import":
                    raw = -p.clamp_min(0) * self.dt
                elif term == "reactive":
                    raw = -q.abs()
                elif term == "tracking":
                    raw = -torch.hypot(p - parameters.get("p_reference_kw", 0), q - parameters.get("q_reference_kvar", 0))
                elif term == "power_violation":
                    raw = -(p - parameters["import_limit_kw"]).clamp_min(0) - (-p - parameters["export_limit_kw"]).clamp_min(0)
                elif term == "branch_overload":
                    rows, cols, groups, count = branch_scope
                    worst = value.new_zeros((len(value), count)).scatter_reduce_(
                        1, groups.expand(len(value), -1), loading[:, rows, cols], reduce="amax"
                    )
                    raw = -(worst - 1).clamp_min(0).sum(dim=-1)
                elif term in {"curtailment", "self_consumption"}:
                    raw = -metrics["curtailment"][:, devices.get("pv", [])].sum(dim=-1)
                    if term == "self_consumption":
                        raw = raw - parameters["solar_export_kwh"]
                elif term in {"soc_reserve", "soc_target"}:
                    selected_bess = metrics["soc"][:, devices.get("bess", [])]
                    ev_ids, ev_soc, _, _ = metrics["ev_end"]
                    selected_ev = devices.get("evse", [])
                    soc = torch.cat((selected_bess, ev_soc[:, selected_ev]), dim=-1)
                    exists = torch.cat((torch.ones_like(selected_bess, dtype=torch.bool), ev_ids[:, selected_ev] != 0), dim=-1)
                    if term == "soc_reserve":
                        error = (parameters.get("minimum", 0) - soc).clamp_min(0) + (
                            soc - parameters.get("maximum", 1)
                        ).clamp_min(0)
                    else:
                        at = parameters.get("at_step")
                        enabled = (index + 1 == metrics["stop"] if at is None
                                   else index + 1 - metrics["start"] == at)
                        error = torch.where(enabled[:, None], (soc - parameters.get("target", 0.5)).abs(), 0)
                    raw = -torch.where(exists, error, 0).sum(dim=-1)
                elif term == "ev_unmet":
                    raw = -metrics["ev_unmet"][:, devices.get("evse", [])].sum(dim=-1)
                elif term == "ev_infeasibility":
                    ids, soc, hours, session = metrics["ev_end"]
                    model = metrics["evse"]
                    charge = session.rated_kw.minimum(model.p_max).minimum(model.rating)
                    if "charge_limit" in parameters:
                        charge = charge.minimum(parameters["charge_limit"])
                    recoverable = (session.efficiency * charge
                                   - model.conversion_loss(charge, torch.zeros_like(charge))).clamp_min(0) * hours
                    needed = ((session.target_soc - soc) * session.capacity_kwh).clamp_min(0)
                    deficit = torch.where(ids != 0, (needed - recoverable).clamp_min(0), 0)
                    raw = -deficit[:, devices.get("evse", [])].sum(dim=-1)
                elif term == "action_variation":
                    raw = -sum((metrics["variation"][kind][:, ids].sum(dim=-1) for kind, ids in devices.items()),
                               torch.zeros_like(value))
                else:
                    hours = parameters["hours"][index] if "hours" in parameters else self.dt
                    raw = torch.zeros_like(value)
                    for axis, power in (("p", p), ("q", q)):
                        reference = parameters.get("p_reference_kw" if axis == "p" else "q_reference_kvar", 0)
                        raw = raw + parameters.get(f"{axis}_rate", 0) * (power * (1 if reference > 0 else -1)
                                                                      ).clamp(0, abs(reference)) * hours
                contributions[name][term] = raw
                value = value + weight * raw / scale
            results[name] = value
        return RewardResult(global_value, results, contributions, cost, teacher)
