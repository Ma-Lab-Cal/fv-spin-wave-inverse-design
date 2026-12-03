"""Forward-model helpers for NeuralMag spin-wave inverse design.

Reusable pieces: nodal absorbing pads, a localized
continuous-wave (optionally multi-frequency) drive, and a lock-in amplitude
extractor at a target frequency over a steady-state window.
"""
import math
import torch
import neuralmag as nm

__all__ = ["absorbing_alpha", "drive_mask", "cw_drive", "lockin_amp", "lockin_weights"]


def absorbing_alpha(state, nx, ny, a_bulk=1e-3, a_max=0.5, pad_x=0, pad_y=0, ramp="linear"):
    """Nodal damping field (nx+1, ny+1, 1) ramped from a_bulk (interior) up to a_max at
    each open boundary within ``pad_x``/``pad_y`` cells (an absorbing 'sponge' that
    suppresses boundary reflections). Returns an nm.Function for ``state.material.alpha``.

    ``ramp``: 'linear'(p=1), 'quad'(p=2), 'cubic'(p=3) or 'quartic'(p=4) -- alpha = a_max*d^p
    where d is the fractional distance into the pad. Higher p has a GENTLER onset at the inner
    edge -> lower impedance-mismatch reflection (a more ADIABATIC absorber), at the cost of
    needing a longer pad to reach high damping. Use together with a waveguide that extends
    THROUGH the pad to the domain edge for a clean adiabatic termination.

    NOTE: alpha enters the LLG RHS directly (not a projected field-term form), so it must be
    NODAL shape (nx+1,ny+1,1) — a CellFunction (nx,ny) will not broadcast.
    """
    dev, dt = state.m.tensor.device, state.m.tensor.dtype
    a = torch.full((nx + 1, ny + 1, 1), a_bulk, dtype=dt, device=dev)
    p = {"linear": 1, "quad": 2, "cubic": 3, "quartic": 4}.get(ramp, 1)
    if pad_x:
        r = torch.linspace(0, 1, pad_x, dtype=dt, device=dev)        # 0 at wall .. 1 at inner edge
        a[:pad_x, :, 0] = torch.maximum(a[:pad_x, :, 0], (a_max * (1 - r) ** p)[:, None])
        a[-pad_x:, :, 0] = torch.maximum(a[-pad_x:, :, 0], (a_max * r ** p)[:, None])
    if pad_y:
        r = torch.linspace(0, 1, pad_y, dtype=dt, device=dev)
        a[:, :pad_y, 0] = torch.maximum(a[:, :pad_y, 0], (a_max * (1 - r) ** p)[None, :])
        a[:, -pad_y:, 0] = torch.maximum(a[:, -pad_y:, 0], (a_max * r ** p)[None, :])
    return nm.Function(state, shape=(1,), tensor=a)


def drive_mask(nx, ny, cols, rows, h0, axis, device, dtype=torch.float64):
    """Localized antenna amplitude field (nx+1, ny+1, 3): h0 along ``axis`` (0/1/2)
    on nodes within ``cols`` x ``rows`` (slices over the node grid)."""
    m = torch.zeros((nx + 1, ny + 1, 3), dtype=dtype, device=device)
    m[cols, rows, axis] = h0
    return m


def cw_drive(state, mask_attr, freqs):
    """Continuous-wave drive callable: sum_f mask * sin(2 pi f t). ``mask_attr`` is
    the name of a state attribute holding the antenna amplitude field. The constant
    mask is closure-captured (the drive is not a design variable)."""
    mask = getattr(state, mask_attr)
    omegas = [2 * math.pi * f for f in freqs]

    def h(t):
        out = mask * torch.sin(omegas[0] * t)
        for w in omegas[1:]:
            out = out + mask * torch.sin(w * t)
        return out

    return h


def lockin_weights(times, freq, window_frac=0.5):
    """Complex lock-in weights e^{-i w t} over the late ``window_frac`` of the run
    (steady-state window). times: (T,) tensor."""
    T = float(times[-1])
    w = 2 * math.pi * freq
    win = (times >= (1.0 - window_frac) * T).to(times.dtype)
    return (torch.cos(w * times) - 1j * torch.sin(w * times)) * win


def lockin_amp(traj, region, comp, weights):
    """|lock-in amplitude| of magnetization component ``comp`` at the given freq
    (encoded in ``weights``), summed over a node ``region`` (tuple of slices),
    integrated over time. traj: (T, nx+1, ny+1, 3)."""
    sig = traj[(slice(None),) + region + (comp,)]            # (T, *region)
    sig = sig.reshape(sig.shape[0], -1).mean(dim=1)          # (T,)
    return torch.abs((sig.to(torch.complex128) * weights).sum())
