"""Differentiable explicit time integration of the FULL nonlinear LLG on NeuralMag's 2-D single-layer discretisation
(nonlinear power router, 2026-10-18).

  dm/dt = -g [ m x H + a m x (m x H) ],  g = gamma' / (1 + a^2),  H = H_ex(m) + H_demag(m) + H_bias + h_drive(t)

Field: NeuralMag's own discretisation, re-implemented batched with rho explicit (as nmag.freq.PlanarField, which is
== NeuralMag to 3e-16): Q1-FEM exchange with lumped mass (all three components), cell-averaged open-boundary FFT demag
with NeuralMag's Newell tensor (full 3x3), Ms*rho-weighted cell->node projection. Nothing is linearised: |m| = 1, the
cone angle, the m_z reduction and every harmonic are integrated.
Integrator: classical RK4 at a fixed step dt = T / spp (integer steps per drive period, so lock-in sums over whole periods
are leakage-free), |m| renormalised after every step.
Gradient: TDSolve (torch.autograd.Function) returns lock-in phasors of (m_x, m_y) over a window; its backward is the
discrete adjoint of the RK4 map by checkpointed recomputation (forward without graph, states stored every `seg` steps;
backward re-runs each segment with autograd in reverse order) -> exact gradient of the discrete forward map w.r.t. rho.

Conventions match nmag.freq / scripts/fdopt: phasor x with m_xy(t) = Re[x e^{+i w t}], drive h(t) = env(t) (mc cos wt + ms sin wt),
masks (nx+1, ny+1, 3) as fdopt.line_masks.
"""
from __future__ import annotations

import math
import os
from typing import Callable, Optional

import numpy as np
import torch

from .freq import GAMMA_PRIME, PlanarField

_PADS = ([0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0])


def _c2n(c):
    P = torch.nn.functional.pad
    return P(c, [0, 1, 0, 1]) + P(c, [1, 0, 0, 1]) + P(c, [0, 1, 1, 0]) + P(c, [1, 0, 1, 0])


class Field3:
    """exchange + demag nodal field of a full 3-component nodal m: (3, nx+1, ny+1) -> (3, nx+1, ny+1)."""

    def __init__(self, state, dtype=torch.float32):
        pf = PlanarField(state)
        self.dtype = dtype
        self.M0 = [[float(pf.M0[a, b]) for b in range(4)] for a in range(4)]
        self.PBAR = [float(v) for v in pf.PBAR]
        self.vol, self.mu0 = pf.vol, pf.mu0
        self.nx, self.ny = pf.nx, pf.ny
        self.A = pf.A.to(dtype)
        self.Ms = pf.Ms.to(dtype)
        N = pf.ff3.N.to(dtype)                                     # (3, 3, 2nx, ny+1)
        self.N = N
        self.pairs = [(i, j) for i in range(3) for j in range(3) if float(N[i, j].abs().max()) > 0.0]

    def coeffs(self, rho):
        rho = rho.to(self.dtype)
        wex = 2.0 * self.A * rho
        P_ = torch.nn.functional.pad
        massc = self.vol * (-self.mu0) * self.Ms * rho
        P = self.PBAR
        mex = (P_(massc * P[0], [0, 1, 0, 1]) + P_(massc * P[1], [1, 0, 0, 1]) + P_(massc * P[2], [0, 1, 1, 0])
               + P_(massc * P[3], [1, 0, 1, 0]))
        wd = rho * self.Ms
        md = _c2n(wd)
        return wex, mex, wd, md

    def __call__(self, m, c):
        wex, mex, wd, md = c
        nx, ny = self.nx, self.ny
        f = (m[:, :-1, :-1], m[:, :-1, 1:], m[:, 1:, :-1], m[:, 1:, 1:])
        P_ = torch.nn.functional.pad
        M0 = self.M0
        hex_ = 0
        for a in range(4):
            Ca = M0[a][0] * f[0] + M0[a][1] * f[1] + M0[a][2] * f[2] + M0[a][3] * f[3]
            hex_ = hex_ + P_(wex * Ca, _PADS[a])
        hex_ = hex_ / mex
        Vc = 0.25 * (f[0] + f[1] + f[2] + f[3])                   # (3, nx, ny)
        F = torch.fft.rfftn(wd * Vc, s=(2 * nx, 2 * ny), dim=(-2, -1))
        N = self.N
        rows = []
        for i in range(3):
            acc = 0
            for j in range(3):
                if (i, j) in self.pairs:
                    acc = acc + N[i, j] * F[j]
            rows.append(acc if torch.is_tensor(acc) else torch.zeros_like(F[0]))
        Hc = torch.fft.irfftn(torch.stack(rows), s=(2 * nx, 2 * ny), dim=(-2, -1))[:, :nx, :ny]
        hd = _c2n(wd * Hc) / md
        return hex_ + hd


def _cross(a, b):
    return torch.stack((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


class NLLLG:
    """Nonlinear LLG system on a fixed mesh: alpha (nx+1, ny+1), bias (3,), drive masks (nx+1, ny+1, 3), f0.
    ``env(t)`` (float -> float) scales the drive (ramp, bursts, power level)."""

    def __init__(self, state, alpha, bias, mc, ms, f0, dtype=torch.float32, spp: Optional[int] = None, field=None):
        self.dtype = dtype
        self.F = Field3(state, dtype) if field is None else field
        self.alpha = alpha.to(dtype).reshape(self.F.nx + 1, self.F.ny + 1)
        self.g = (GAMMA_PRIME / (1.0 + self.alpha ** 2)).to(dtype)
        self.bias = torch.as_tensor(bias, dtype=dtype, device=self.alpha.device).reshape(3, 1, 1)
        self.mc = mc.to(dtype).permute(2, 0, 1).contiguous()
        self.ms = ms.to(dtype).permute(2, 0, 1).contiguous()
        self.f0 = float(f0); self.w = 2 * math.pi * self.f0
        self.spp = spp
        self.dt = None if spp is None else 1.0 / (self.f0 * spp)

    def rhs(self, m, t, c, amp):
        H = self.F(m, c) + self.bias
        if amp != 0.0:
            H = H + amp * (math.cos(self.w * t) * self.mc + math.sin(self.w * t) * self.ms)
        mxH = _cross(m, H)
        return -self.g * (mxH + self.alpha * _cross(m, mxH))

    def step(self, m, t, c, env):
        dt = self.dt
        a0, a1, a2 = env(t), env(t + 0.5 * dt), env(t + dt)
        k1 = self.rhs(m, t, c, a0)
        k2 = self.rhs(m + 0.5 * dt * k1, t + 0.5 * dt, c, a1)
        k3 = self.rhs(m + 0.5 * dt * k2, t + 0.5 * dt, c, a1)
        k4 = self.rhs(m + dt * k3, t + dt, c, a2)
        mn = m + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return mn / torch.sqrt((mn * mn).sum(0, keepdim=True))

    def rhs_tab(self, m, c, dc, ds):
        """rhs with the drive given as tensors dc = env cos(wt), ds = env sin(wt) (CUDA-graph form of rhs)."""
        H = self.F(m, c) + self.bias + dc * self.mc + ds * self.ms
        mxH = _cross(m, H)
        return -self.g * (mxH + self.alpha * _cross(m, mxH))

    def step_tab(self, m, c, Dk):
        """step() with the drive tabulated: Dk (3 stage times t, t+dt/2, t+dt; 2 [cos, sin] coefficients)."""
        dt = self.dt
        k1 = self.rhs_tab(m, c, Dk[0, 0], Dk[0, 1])
        k2 = self.rhs_tab(m + 0.5 * dt * k1, c, Dk[1, 0], Dk[1, 1])
        k3 = self.rhs_tab(m + 0.5 * dt * k2, c, Dk[1, 0], Dk[1, 1])
        k4 = self.rhs_tab(m + dt * k3, c, Dk[2, 0], Dk[2, 1])
        mn = m + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return mn / torch.sqrt((mn * mn).sum(0, keepdim=True))

    def spectral_radius(self, rho, iters=60):
        """largest |eigenvalue| of the linearised operator at m = z (power iteration) -> stable RK4 step."""
        c = self.F.coeffs(rho)
        m0 = torch.zeros((3, self.F.nx + 1, self.F.ny + 1), dtype=self.dtype, device=self.alpha.device); m0[2] = 1.0
        H0 = self.F(m0, c) + self.bias
        v = torch.randn_like(m0); v[2] = 0
        lam = 0.0
        for _ in range(iters):
            mp = m0 + 1e-3 * v / v.norm()
            d = (self.rhs(mp, 0.0, c, 0.0) - self.rhs(m0, 0.0, c, 0.0)) / 1e-3
            d[2] = 0
            lam = float(d.norm())
            v = d
        return lam


class LockIn:
    """window sums over whole periods: phasors of (m_x, m_y) at harmonics hs (e^{+i w t} convention: x_h = (2/N) sum m e^{-i h w t})."""

    def __init__(self, sys_: NLLLG, k0: int, k1: int, hs=(1,)):
        self.k0, self.k1, self.hs = k0, k1, hs
        self.N = k1 - k0
        self.s = sys_

    def weights(self, k):
        t = k * self.s.dt
        return {h: (math.cos(h * self.s.w * t), -math.sin(h * self.s.w * t)) for h in self.hs}


# ------------------------------------------------------------------------------------------ CUDA-graph blocks
# The integrator is launch-bound (a few hundred small kernels per RK4 step on a ~2e5-node mesh), so blocks of S steps are
# captured once as CUDA graphs (forward: no-grad block with lock-in accumulation; backward: one checkpoint segment's
# recomputation + autograd.grad) and replayed with the per-step drive and lock-in coefficients supplied as tensors.
# Same RK4 arithmetic as the eager path (to fp rounding); disable with TD_GRAPH=0.
GBLOCK = int(os.environ.get("TD_GBLOCK", 40))


def _graph_ok(sys_, on_step=None):
    return (os.environ.get("TD_GRAPH", "1") == "1" and isinstance(sys_, NLLLG) and on_step is None
            and sys_.alpha.is_cuda)


def _drive_table(sys_, env, k0, k1):
    dt, w = sys_.dt, sys_.w
    D = np.zeros((k1 - k0, 3, 2))
    for i, k in enumerate(range(k0, k1)):
        t = k * dt
        for j, tj in enumerate((t, t + 0.5 * dt, t + dt)):
            a = env(tj)
            D[i, j, 0], D[i, j, 1] = a * math.cos(w * tj), a * math.sin(w * tj)
    return torch.tensor(D, dtype=sys_.dtype, device=sys_.alpha.device)


def _lock_table(sys_, locks, pairs, k0, k1):
    """W[i, p] = lock-in weights (cos, -sin)(h w t_{k+1}) of pair p = (lock, h) for step k = k0 + i, 0 outside its window."""
    dt, w = sys_.dt, sys_.w
    W = np.zeros((k1 - k0, len(pairs), 2))
    for p, (li, h) in enumerate(pairs):
        L = locks[li]
        a, b = max(k0, L.k0), min(k1, L.k1)                  # steps k with L.k0 < k+1 <= L.k1
        if b <= a:
            continue
        t = (np.arange(a, b) + 1) * dt
        W[a - k0:b - k0, p, 0] = np.cos(h * w * t)
        W[a - k0:b - k0, p, 1] = -np.sin(h * w * t)
    return torch.tensor(W, dtype=sys_.dtype, device=sys_.alpha.device)


def _capture(body, warm=1):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            body()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()                                 # the graph's private pool cannot reuse the warm-up's cached blocks
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = body()
    return g, out


class _FwdBlock:
    """no-grad S-step block: m <- step^S(m), acc[p] += W[s, p] * m[:2] (pairs p = (lock, harmonic))."""

    def __init__(self, sys_, S, P, c):
        nn, dev, dt_ = (sys_.F.nx + 1, sys_.F.ny + 1), sys_.alpha.device, sys_.dtype
        self.S, self.P = S, P
        self.m = torch.zeros((3,) + nn, dtype=dt_, device=dev)
        self.c = tuple(x.detach().clone() for x in c)
        self.D = torch.zeros((S, 3, 2), dtype=dt_, device=dev)
        self.W = torch.zeros((S, max(P, 1), 2), dtype=dt_, device=dev)
        self.acc = torch.zeros((max(P, 1), 2, 2) + nn, dtype=dt_, device=dev)

        def body():
            with torch.no_grad():
                m = self.m
                for s in range(S):
                    m = sys_.step_tab(m, self.c, self.D[s])
                    if P:
                        self.acc.add_(self.W[s, :, :, None, None, None] * m[None, None, :2])
                self.m.copy_(m)
            return None
        self.m[2] = 1.0
        self.g, _ = _capture(body)

    def load(self, m, c):
        with torch.no_grad():
            self.m.copy_(m)
            for a, b in zip(self.c, c):
                a.copy_(b)
            self.acc.zero_()


class _BwdBlock:
    """one checkpoint segment of S steps: (gm, gr) = d/d(m0, rho) [ sum_s sum_l (A[s,l,0] G[l,0] + A[s,l,1] G[l,1]) . m_s[:2]
    + lam . m_S ]  (G = upstream phasor gradients, A = lock-in weights, lam = adjoint state entering from the next segment)."""

    def __init__(self, sys_, S, nl, rho_shape):
        nn, dev, dt_ = (sys_.F.nx + 1, sys_.F.ny + 1), sys_.alpha.device, sys_.dtype
        self.S, self.nl = S, nl
        self.m0 = torch.zeros((3,) + nn, dtype=dt_, device=dev); self.m0[2] = 1.0
        self.m0.requires_grad_(True)
        self.r = torch.ones(rho_shape, dtype=dt_, device=dev).requires_grad_(True)
        self.D = torch.zeros((S, 3, 2), dtype=dt_, device=dev)
        self.A = torch.zeros((S, nl, 2), dtype=dt_, device=dev)
        self.G = torch.zeros((nl, 2, 2) + nn, dtype=dt_, device=dev)
        self.lam = torch.zeros((3,) + nn, dtype=dt_, device=dev)

        def body():
            with torch.enable_grad():
                c = sys_.F.coeffs(self.r)
                m = self.m0
                Ls = 0
                for s in range(S):
                    m = sys_.step_tab(m, c, self.D[s])
                    Wk = (self.A[s, :, 0, None, None, None] * self.G[:, 0] + self.A[s, :, 1, None, None, None] * self.G[:, 1]).sum(0)
                    Ls = Ls + (Wk * m[:2]).sum()
                Ls = Ls + (self.lam * m).sum()
                gm, gr = torch.autograd.grad(Ls, [self.m0, self.r])
            return gm, gr
        self.g, (self.gm, self.gr) = _capture(body)


def _block(sys_, key, make):
    cache = sys_.__dict__.setdefault("_graphs", {})
    key = key + (sys_.dt,)
    if key not in cache:
        cache[key] = make()
    return cache[key]


def _eager_steps(sys_, m, c, k_a, k_b, env, locks, accs, on_step=None, ck=None, seg=0, kstart=0, kend=None):
    for k in range(k_a, k_b):
        t = k * sys_.dt
        m = sys_.step(m, t, c, env)
        for L, acc in zip(locks, accs):
            if L.k0 < k + 1 <= L.k1:
                for h, (cr, ci) in L.weights(k + 1).items():
                    acc[h][0] += cr * m[:2]
                    acc[h][1] += ci * m[:2]
        if on_step is not None:
            on_step(k + 1, m)
        if seg and (k + 1 - kstart) % seg == 0 and k + 1 < kend:
            ck.append(m.clone())
    return m


def run_forward(sys_: NLLLG, rho, steps: int, env: Callable, lock=None, seg: int = 0,
                m0=None, on_step: Optional[Callable] = None, kstart: int = 0):
    """no-grad forward over steps kstart .. kstart+steps (absolute step index k <-> t = k dt). ``lock``: one LockIn or a list.
    Returns dict: phasors {h: (2[re,im], 2[x,y], nxn, nyn)} (list of dicts for a list of lock-ins), final m, checkpoints."""
    locks = lock if isinstance(lock, (list, tuple)) else ([lock] if lock is not None else [])
    with torch.no_grad():
        c = sys_.F.coeffs(rho)
        m = m0.clone() if m0 is not None else _zstate(sys_)
        ck = [m.clone()] if seg else None
        accs = [{h: torch.zeros((2, 2, sys_.F.nx + 1, sys_.F.ny + 1), dtype=sys_.dtype, device=m.device) for h in L.hs} for L in locks]
        k, kend = kstart, kstart + steps
        if _graph_ok(sys_, on_step):
            S = seg or GBLOCK
            nblk = steps // S
            if nblk:
                pairs = [(li, h) for li, L in enumerate(locks) for h in L.hs]
                fb = _block(sys_, ("fwd", S, len(pairs)), lambda: _FwdBlock(sys_, S, len(pairs), c))
                fb.load(m, c)
                Dt = _drive_table(sys_, env, kstart, kstart + nblk * S)
                Wt = _lock_table(sys_, locks, pairs, kstart, kstart + nblk * S) if pairs else None
                for b in range(nblk):
                    fb.D.copy_(Dt[b * S:(b + 1) * S])
                    if pairs:
                        fb.W[:, :len(pairs)].copy_(Wt[b * S:(b + 1) * S])
                    fb.g.replay()
                    if seg and (b + 1) * S < steps:
                        ck.append(fb.m.clone())
                m = fb.m.clone()
                for p, (li, h) in enumerate(pairs):
                    accs[li][h] += fb.acc[p]
                k = kstart + nblk * S
        m = _eager_steps(sys_, m, c, k, kend, env, locks, accs, on_step, ck, seg, kstart, kend)
        phs = [{h: (2.0 / L.N) * a for h, a in acc.items()} for L, acc in zip(locks, accs)]
    ph = phs if isinstance(lock, (list, tuple)) else (phs[0] if phs else {})
    return {"phasor": ph, "m": m, "ckpt": ck}


def _zstate(sys_):
    m = torch.zeros((3, sys_.F.nx + 1, sys_.F.ny + 1), dtype=sys_.dtype, device=sys_.alpha.device)
    m[2] = 1.0
    return m


class TDSolve(torch.autograd.Function):
    """fundamental-harmonic phasors over one or several lock-in windows, differentiable in rho.
    ``lock``: a LockIn -> (2[re,im], 2[x,y], nxn, nyn); a list of LockIns -> (n_windows, 2, 2, nxn, nyn)."""

    @staticmethod
    def forward(ctx, rho, sys_, steps, env, lock, seg):
        locks = list(lock) if isinstance(lock, (list, tuple)) else [lock]
        out = run_forward(sys_, rho.detach(), steps, env, locks, seg=seg)
        ctx.sys_, ctx.steps, ctx.env, ctx.locks, ctx.seg = sys_, steps, env, locks, seg
        ctx.single = not isinstance(lock, (list, tuple))
        ctx.ckpt = out["ckpt"]
        ctx.save_for_backward(rho.detach())
        X = torch.stack([ph[1] for ph in out["phasor"]])
        return X[0] if ctx.single else X

    @staticmethod
    def backward(ctx, gX):
        (rho,) = ctx.saved_tensors
        sys_, steps, env, locks, seg = ctx.sys_, ctx.steps, ctx.env, ctx.locks, ctx.seg
        gX = gX[None] if ctx.single else gX
        gX = [gX[i].to(sys_.dtype) * (2.0 / L.N) for i, L in enumerate(locks)]
        k_first = min(L.k0 for L in locks)
        lam = None
        grho = torch.zeros_like(rho, dtype=sys_.dtype)
        nseg = len(ctx.ckpt)
        bb = None
        if _graph_ok(sys_) and seg:
            bb = _block(sys_, ("bwd", seg, len(locks), tuple(rho.shape)), lambda: _BwdBlock(sys_, seg, len(locks), tuple(rho.shape)))
            with torch.no_grad():
                bb.r.copy_(rho.to(sys_.dtype))
                bb.G.copy_(torch.stack(gX))
            nfull = steps // seg
            Dt = _drive_table(sys_, env, 0, nfull * seg)
            At = _lock_table(sys_, locks, [(li, 1) for li in range(len(locks))], 0, nfull * seg)
        for si in range(nseg - 1, -1, -1):
            k_lo = si * seg
            k_hi = min(steps, k_lo + seg)
            if lam is None and k_hi <= k_first:
                continue                                     # nothing downstream depends on this segment
            if bb is not None and k_hi - k_lo == seg:
                with torch.no_grad():
                    bb.m0.copy_(ctx.ckpt[si])
                    bb.D.copy_(Dt[k_lo:k_hi])
                    bb.A.copy_(At[k_lo:k_hi])
                    if lam is None:
                        bb.lam.zero_()
                    else:
                        bb.lam.copy_(lam)
                bb.g.replay()
                lam = bb.gm.clone()
                grho += bb.gr
                continue
            m0 = ctx.ckpt[si].detach().requires_grad_(True)
            r = rho.detach().to(sys_.dtype).requires_grad_(True)
            with torch.enable_grad():
                c = sys_.F.coeffs(r)
                m = m0
                L_ = 0
                for k in range(k_lo, k_hi):
                    m = sys_.step(m, k * sys_.dt, c, env)
                    for L, g in zip(locks, gX):
                        if L.k0 < k + 1 <= L.k1:
                            cr, ci = L.weights(k + 1)[1]
                            L_ = L_ + ((cr * g[0] + ci * g[1]) * m[:2]).sum()
                if lam is not None:
                    L_ = L_ + (lam * m).sum()
                if not torch.is_tensor(L_):
                    continue
                gm, gr = torch.autograd.grad(L_, [m0, r])
            lam = gm.detach()
            grho += gr.detach()
            del m, L_, c
        ctx.ckpt = None
        return grho.to(rho.dtype), None, None, None, None, None


class _LinField:
    def __init__(self, nx, ny):
        self.nx, self.ny = nx, ny

    def coeffs(self, rho):
        return None


class LinLLG:
    """LINEARISED LLG about m0 = +z in the time domain: the FDFD operator (nmag.freq.PlanarLLG) integrated in time,
      dX/dt = -g (J - a) (H_t X - p X + h_t(t)),   X = (m_x, m_y) small-signal,  J(a, b) = (-b, a),
    p = h_bias,z + h_demag,z[z] (static internal field). Exactly linear in the drive: any power dependence of the routing
    vanishes by construction; used to confirm that the nonlinear router's switching is a nonlinear-LLG effect.
    Same step/lock-in interface as NLLLG (state X: (2, nx+1, ny+1); start from zeros)."""

    def __init__(self, state, alpha, bias, mc, ms, f0, rho, spp, dtype=torch.float64):
        from .freq import PlanarLLG
        self.op = PlanarLLG(state, alpha.reshape(*alpha.shape[:2], 1) if alpha.dim() == 2 else alpha, bias, 2 * math.pi * f0, rho=rho)
        self.dtype = dtype
        nx1, ny1 = self.op.shape
        self.F = _LinField(nx1 - 1, ny1 - 1)
        self.alpha = self.op.alpha.to(dtype)
        self.g = self.op.g.to(dtype)
        self.p = self.op.p.to(dtype)
        self.mc = mc[..., :2].to(dtype).permute(2, 0, 1).contiguous()
        self.ms = ms[..., :2].to(dtype).permute(2, 0, 1).contiguous()
        self.f0 = float(f0); self.w = 2 * math.pi * self.f0
        self.spp, self.dt = spp, 1.0 / (self.f0 * spp)

    def rhs(self, X, t, amp):
        q = self.op.Ht(X[None].to(self.op.rdtype))[0].to(self.dtype) - self.p * X
        if amp != 0.0:
            q = q + amp * (math.cos(self.w * t) * self.mc + math.sin(self.w * t) * self.ms)
        Jq = torch.stack((-q[1], q[0]))
        return -self.g * (Jq - self.alpha * q)

    def step(self, X, t, c, env):
        dt = self.dt
        a0, a1, a2 = env(t), env(t + 0.5 * dt), env(t + dt)
        k1 = self.rhs(X, t, a0)
        k2 = self.rhs(X + 0.5 * dt * k1, t + 0.5 * dt, a1)
        k3 = self.rhs(X + 0.5 * dt * k2, t + 0.5 * dt, a1)
        k4 = self.rhs(X + dt * k3, t + dt, a2)
        return X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    def zeros(self):
        return torch.zeros((2, self.F.nx + 1, self.F.ny + 1), dtype=self.dtype, device=self.alpha.device)
