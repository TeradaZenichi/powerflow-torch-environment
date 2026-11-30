"""Device-resident dispatch actions in per unit on the total kVA base."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TensorAction:
    """P/Q in the last axis, using positive charging and positive Q injection.

    BESS shape is (batch, devices, 2) for total commands or (batch, devices,
    3, 2) for independent phase commands ordered a/b/c. PV has one slot per
    aggregate device or connected dispatch leg. EVSE has one slot per device.
    Omitted BESS/EVSE commands are zero. Omitted PV P follows availability.
    """

    bess: torch.Tensor | None = None
    pv: torch.Tensor | None = None
    evse: torch.Tensor | None = None


def prepare_action(action, env, index):
    if action is None:
        action = TensorAction()
    if not isinstance(action, TensorAction):
        raise TypeError("Expected a TensorAction")
    valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def physical(value, shapes, default):
        nonlocal valid
        if value is None:
            return default
        if (tuple(value.shape) not in shapes or value.device != env.device or value.dtype != env.dtype):
            raise ValueError(f"Action must have shape in {shapes} and match environment device and dtype")
        finite = torch.isfinite(value)
        valid = valid & finite.flatten(1).all(dim=-1)
        return torch.where(finite, value, 0) * env.base_kva

    shape = env.zero_bess.shape
    bess = physical(action.bess, (shape, (*shape[:2], 2)), env.zero_bess)
    phases = env.bess.phases[..., None]
    if bess.ndim == 3:
        bess = torch.where(phases, (bess / phases.sum(dim=-2))[:, :, None], 0)
    elif len(env.case.bess):
        valid = valid & (phases | (bess == 0)).flatten(1).all(dim=-1)
        first = bess.gather(dim=2, index=env.first_bess_phase.expand(env.num_envs, -1, 1, 2))
        equal = torch.isclose(bess, first, rtol=1e-8, atol=1e-12)
        valid = valid & (env.per_phase_bess | ~phases | equal).flatten(1).all(dim=-1)

    available = env.pv_available[index]
    default_pv = torch.stack((available, torch.zeros_like(available)), dim=-1)
    pv = physical(action.pv, (default_pv.shape,), default_pv)
    evse = physical(action.evse, (env.zero_evse.shape,), env.zero_evse)
    valid = valid & (env.evse.controlled[:, None] | (evse == 0)).flatten(1).all(dim=-1)
    valid = valid & (env.evse.v2g | (evse[..., 0] >= 0)).all(dim=-1)
    return bess, pv, evse, valid
