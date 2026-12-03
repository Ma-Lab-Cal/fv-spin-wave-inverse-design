"""Frequency-domain (FDFD) solver for the LLG equation linearised about the relaxed equilibrium.

Replaces the nonlinear time-domain solve (NeuralMag LLGSolver + lock-in) when the drive is weak and single-tone.
Everything physical is taken from NeuralMag's own compiled field functions, so the
discretisation (nodal FEM exchange, FFT demag with the Newell tensor, rho weighting, void "ghost" nodes, nodal
Gilbert alpha incl. absorbing pads) is identical to the time-domain model by construction.

Conventions
-----------
m(t) = m0 + Re[ M e^{+i w t} ],  drive h_d(t) = mask_cos cos(wt) + mask_sin sin(wt) = Re[ H e^{+i w t} ],
H = mask_cos - i mask_sin.  The repo's lock-in phasor  sum_win m(t) e^{-i w t}  equals (N_win/2) M  in steady state,
so M is directly comparable with ``nmag.ports.cell_phasor`` / ``transverse_phasor`` output after scaling.

Linearisation (exact first-order expansion of NeuralMag's llg_rhs, h = h_lin(m) + h_bias, h_lin = exchange + demag):
    L v = -g [ m0 x h_lin(v) + v x h0 + a ( m0 x (m0 x h_lin(v)) + v x (m0 x h0) + m0 x (v x h0) ) ],
    g = GAMMA_PRIME / (1 + a^2),   h0 = h_lin(m0) + h_bias.
Unknowns are the two tangent components x = (x1, x2) of M in a per-node orthonormal basis (e1, e2) perpendicular to
m0 (M = x1 e1 + x2 e2).  The system is   A x = b,  A = i w - E^T L E,  b = E^T G(H),
G(H) = -g [ m0 x H + a m0 x (m0 x H) ].  All operators are scaled by 1/w for conditioning (A_s = A / w).

Adjoint:  for a real objective J(M),  dJ/dp = Re[ lam^H d(b - A x)/dp ],  A^H lam = dJ/dx* (torch's complex grad).
A^H is applied with the exact transpose of the discrete h_lin.

Components
----------
PlanarLLG        fast operator for m0 = +-z (every single-layer FVMSW device: relax() leaves m = z exactly). Tangent form
                 E^T L E x = -g (J - a)(H_t x - p x), p = h0.m0, J(a,b) = (-b,a); PlanarField = NeuralMag's Q1 exchange +
                 Newell-tensor FFT demag re-implemented batched/real with rho explicit (== NeuralMag to 3e-16).
LinearLLG        general reference (tilted m0) built directly on NeuralMag's resolved field functions (3x slower).
TridiagPreconditioner  probed block-tridiagonal-in-x approximation of the operator (period-3 probing, far field folded
                 into the band), solved exactly by block cyclic reduction ('bcr', narrow meshes) or sequential block LU
                 ('thomas', wide meshes; factors shared with the adjoint). complex64 factors -> use flexible GMRES.
gmres            restarted (F)GMRES, CGS2; restart must exceed the iteration count (default_restart).
FDSolve          torch.autograd.Function: x = A(rho)^{-1} b with the adjoint backward pass.
GraphFn/graphed  CUDA-graph capture of matvec / preconditioner.

Usage
-----
    op = PlanarLLG(state, alpha_nodal, bias, omega, rho=rho)            # state relaxed, exchange+demag(+bias) registered
    P = TridiagPreconditioner(op)                                       # probe + factorise (forward and adjoint)
    b = op.drive_rhs(mask_cos, mask_sin)
    x = FDSolve.apply(rho, op, b, P, {"tol": 1e-8})                     # (2, nx+1, ny+1) complex = (M_x, M_y)
    J = objective(x); J.backward()                                      # dJ/drho in rho.grad
Validation and benchmarks: scripts/fdfd/.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

GAMMA_PRIME = 221276.14725379366          # == neuralmag.common.llg.GAMMA_PRIME


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cross product over the last axis (works for real and complex tensors, broadcasts)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return torch.stack((a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0), dim=-1)


def tangent_basis(m0: torch.Tensor):
    """Per-node orthonormal (e1, e2) perpendicular to m0 (shape (..., 3)). e1 = normalised projection of x (or y where
    m0 is nearly parallel to x), e2 = m0 x e1. For m0 = +z this is (x, y), i.e. M = M_x + ... matches transverse_phasor."""
    ex = torch.zeros_like(m0); ex[..., 0] = 1.0
    ey = torch.zeros_like(m0); ey[..., 1] = 1.0
    ref = torch.where((m0[..., 0:1].abs() > 0.9), ey, ex)
    e1 = ref - (ref * m0).sum(-1, keepdim=True) * m0
    e1 = e1 / e1.norm(dim=-1, keepdim=True)
    e2 = _cross(m0, e1)
    return e1, e2


class FastField:
    """Fused, complex-native re-implementation of NeuralMag's exchange + demag nodal field (FEM 'nn' discretisation,
    2-D mesh, open-BC FFT demag with NeuralMag's own Newell tensor). rho enters explicitly everywhere (exchange
    weights + lumped mass, demag source and the Ms*rho-weighted cell->node projection), so autograd w.r.t. rho is
    complete. Verified against NeuralMag's resolved functions in scripts/fdfd/check_fastfield.py (rel. err ~1e-15).
    Accepts real or complex nodal fields of shape (nx+1, ny+1, 3)."""

    def __init__(self, state):
        import numpy as np
        self.f_ex = state.resolve("h_exchange", ["m", "rho"])     # works for complex m (pure stencil algebra)
        N = state.N_demag
        nx, ny = state.mesh.n[0], state.mesh.n[1]
        self.nx, self.ny = nx, ny
        dev, dt = state.m.tensor.device, state.m.tensor.dtype
        comps = []
        for i in range(3):
            row = []
            for j in range(3):
                t = N[i][j]
                if not torch.is_tensor(t):
                    t = torch.zeros((2 * nx, ny + 1), dtype=dt, device=dev) + t
                row.append(t.reshape(t.shape[0], t.shape[1]))
            comps.append(torch.stack(row))
        self.N = torch.stack(comps)                                  # (3, 3, 2nx, ny+1) real (half spectrum in y)
        assert self.N.shape[2] == 2 * nx and self.N.shape[3] == ny + 1, self.N.shape
        Ms = state.material.Ms
        Ms = Ms.tensor if hasattr(Ms, "tensor") else torch.as_tensor(Ms, dtype=dt, device=dev)
        self.Ms = Ms.reshape(nx, ny) if Ms.numel() == nx * ny else Ms.reshape(-1)[0].expand(nx, ny)

    @staticmethod
    def _corners_to_nodes(c):
        """scatter-add a cell field (nx, ny, ...) to its 4 corner nodes -> (nx+1, ny+1, ...)."""
        pad = [0, 0] * (c.dim() - 2)
        P = torch.nn.functional.pad
        return (P(c, pad + [0, 1, 0, 1]) + P(c, pad + [1, 0, 0, 1]) + P(c, pad + [0, 1, 1, 0]) + P(c, pad + [1, 0, 1, 0]))

    def demag(self, V, rho):
        nx, ny = self.nx, self.ny
        Vc = 0.25 * (V[:-1, :-1] + V[:-1, 1:] + V[1:, :-1] + V[1:, 1:])          # node -> cell
        w = rho * self.Ms                                                     # (nx, ny)
        src = w[..., None] * Vc
        if src.is_complex():
            S = torch.stack((src.real, src.imag)).permute(0, 3, 1, 2)          # (2, 3, nx, ny)
        else:
            S = src.permute(2, 0, 1)[None]
        F = torch.fft.rfftn(S, s=(2 * nx, 2 * ny), dim=(-2, -1))              # (B, 3, 2nx, ny+1)
        N = self.N
        Hf = torch.stack([N[i, 0] * F[:, 0] + N[i, 1] * F[:, 1] + N[i, 2] * F[:, 2] for i in range(3)], 1)
        Hc = torch.fft.irfftn(Hf, s=(2 * nx, 2 * ny), dim=(-2, -1))[..., :nx, :ny].permute(0, 2, 3, 1)  # (B, nx, ny, 3)
        hc = torch.complex(Hc[0], Hc[1]) if src.is_complex() else Hc[0]
        num = self._corners_to_nodes(w[..., None] * hc)
        den = self._corners_to_nodes(w)
        return num / den[..., None]

    def __call__(self, V, rho):
        return self.f_ex(V, rho) + self.demag(V, rho)


class LinearLLG:
    """Linearised LLG operator on a NeuralMag state.

    Parameters
    ----------
    state : neuralmag State with exchange + demag registered and ``state.m`` relaxed.
    alpha : nodal Gilbert damping tensor (nx+1, ny+1, 1) (e.g. nmag.core.absorbing_alpha(...).tensor).
    h_bias : static external field, broadcastable to (nx+1, ny+1, 3) (A/m).
    omega : angular frequency (rad/s).
    rho : cell density tensor (nx, ny); pass a tensor that requires grad to differentiate through A(rho).
    lin_name : name under which a TotalField('exchange','demag') is (or will be) registered.
    """

    def __init__(self, state, alpha: torch.Tensor, h_bias, omega: float, rho: Optional[torch.Tensor] = None,
                 m0: Optional[torch.Tensor] = None, lin_name: str = "lin", field_names=("exchange", "demag")):
        import neuralmag as nm
        if not hasattr(state, f"h_{lin_name}"):
            nm.TotalField(*field_names).register(state, lin_name)
        self.state = state
        self._hfun = state.resolve(f"h_{lin_name}", ["m", "rho"])
        self.m0 = (state.m.tensor if m0 is None else m0).detach().clone()
        self.shape = self.m0.shape[:-1]                       # (nx+1, ny+1)
        self.device, self.rdtype = self.m0.device, self.m0.dtype
        self.cdtype = torch.complex128 if self.rdtype == torch.float64 else torch.complex64
        self.alpha = alpha.to(self.rdtype).reshape(*self.shape, 1)
        self.g = GAMMA_PRIME / (1.0 + self.alpha ** 2)       # (nx+1, ny+1, 1)
        self.omega = float(omega)
        self.h_bias = torch.as_tensor(h_bias, dtype=self.rdtype, device=self.device).expand(*self.shape, 3)
        self.e1, self.e2 = tangent_basis(self.m0)
        self.n = 2 * self.shape[0] * self.shape[1]           # complex unknowns
        self.set_rho(state.rho.tensor if rho is None else rho)
        self.n_matvec = 0
        self.n_rmatvec = 0
        self._vjp = None

    # ------------------------------------------------------------------ setup
    def set_rho(self, rho: torch.Tensor):
        """(Re)bind the density; recompute the static field h0 (graph kept if rho requires grad)."""
        self.rho = rho
        self.h0 = self._hfun(self.m0, rho) + self.h_bias
        self._h0d = self.h0.detach()
        self._vjp = None

    def h_lin(self, v: torch.Tensor, rho: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exchange + demag field of a real nodal vector field v (linear in v)."""
        return self._hfun(v, self.rho.detach() if rho is None else rho)

    # ------------------------------------------------------------------ real 3-vector operator
    def L3(self, v: torch.Tensor, hv: Optional[torch.Tensor] = None, h0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """L v for a real (or complex, if hv is supplied) nodal 3-vector field v (units 1/s)."""
        m0, a = self.m0, self.alpha
        h0 = self._h0d if h0 is None else h0
        if hv is None:
            hv = self.h_lin(v)
        t1 = _cross(m0, hv) + _cross(v, h0)
        t2 = _cross(m0, _cross(m0, hv)) + _cross(v, _cross(m0, h0)) + _cross(m0, _cross(v, h0))
        return -self.g * (t1 + a * t2)

    # ------------------------------------------------------------------ tangent <-> 3-vector
    def to3(self, x: torch.Tensor) -> torch.Tensor:
        """(2, nx+1, ny+1) tangent components -> (nx+1, ny+1, 3) vector field."""
        return x[0][..., None] * self.e1 + x[1][..., None] * self.e2

    def from3(self, v: torch.Tensor) -> torch.Tensor:
        return torch.stack(((v * self.e1).sum(-1), (v * self.e2).sum(-1)), 0)

    # ------------------------------------------------------------------ complex system A x = b (scaled by 1/w)
    def _hlin_c(self, V: torch.Tensor, rho=None) -> torch.Tensor:
        """h_lin of a complex 3-vector field (real-linear: apply to Re and Im)."""
        hr = self.h_lin(V.real.contiguous(), rho)
        hi = self.h_lin(V.imag.contiguous(), rho)
        return torch.complex(hr, hi)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        """A_s x = (i w x - E^T L E x) / w for complex x of shape (2, nx+1, ny+1)."""
        self.n_matvec += 1
        V = self.to3(x)
        LV = self.L3(V, hv=self._hlin_c(V))
        return 1j * x - self.from3(LV) / self.omega

    def _L3T(self, u: torch.Tensor) -> torch.Tensor:
        """L^T u for a complex 3-vector field u (exact transpose of L3 w.r.t. the Euclidean inner product).
        L v = -g[ m0 x hv + v x h0 + a( m0 x (m0 x hv) + v x (m0 x h0) + m0 x (v x h0) ) ] with hv = H v.
        Write w = g u. Terms in hv:  <w, m0 x hv> = <hv, w x m0>;  <w, m0 x (m0 x hv)> = <hv, (w x m0) x m0>.
        Terms in v:  <w, v x h0> = <v, h0 x w>;  <w, v x c> = <v, c x w> with c = m0 x h0;
                     <w, m0 x (v x h0)> = <(w x m0), v x h0> = <v, h0 x (w x m0)>.
        So L^T u = -[ H^T( w x m0 + a (w x m0) x m0 ) + h0 x w + a( c x w + h0 x (w x m0) ) ]."""
        m0, a, h0 = self.m0, self.alpha, self._h0d
        w = self.g * u
        wxm = _cross(w, m0)
        q = wxm + a * _cross(wxm, m0)
        c = _cross(m0, h0)
        loc = _cross(h0, w) + a * (_cross(c, w) + _cross(h0, wxm))
        return -(self._hlinT_c(q) + loc)

    def _hlinT_c(self, Q: torch.Tensor) -> torch.Tensor:
        """H^T applied to a complex 3-vector field (VJP of the linear field function; graph built once)."""
        if self._vjp is None:
            z = torch.zeros_like(self.m0)
            rho = self.rho.detach()
            _, self._vjp = torch.func.vjp(lambda v: self._hfun(v, rho), z)
        (gr,) = self._vjp(Q.real.contiguous())
        (gi,) = self._vjp(Q.imag.contiguous())
        return torch.complex(gr, gi)

    def rmatvec(self, y: torch.Tensor) -> torch.Tensor:
        """A_s^H y = (-i w y - E^T L^T E y) / w   (E real orthonormal per node, L real)."""
        self.n_rmatvec += 1
        U = self.to3(y)
        return -1j * y - self.from3(self._L3T(U)) / self.omega

    def drive_rhs(self, mask_cos: torch.Tensor, mask_sin: torch.Tensor) -> torch.Tensor:
        """b_s = E^T G(H) / w with H = mask_cos - i mask_sin (e^{+iwt} convention)."""
        H = torch.complex(mask_cos.to(self.rdtype), -mask_sin.to(self.rdtype))
        m0 = self.m0.to(self.cdtype)
        G = -self.g * (_cross(m0, H) + self.alpha * _cross(m0, _cross(m0, H)))
        return self.from3(G) / self.omega

    def residual_param(self, x: torch.Tensor, b: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        """r(rho) = b - A_s(rho) x with x, b frozen and the rho dependence (h_lin and h0) differentiable.
        Used by the adjoint: dJ/drho = d/drho Re< lam, r(rho) >."""
        h0 = self._hfun(self.m0, rho) + self.h_bias
        V = self.to3(x.detach())
        LV = self.L3(V, hv=self._hlin_c(V, rho), h0=h0)
        Ax = 1j * x.detach() - self.from3(LV) / self.omega
        return b.detach() - Ax

    # ------------------------------------------------------------------ helpers
    def full(self, x: torch.Tensor) -> torch.Tensor:
        """Tangent solution -> complex nodal 3-vector phasor M (nx+1, ny+1, 3)."""
        return self.to3(x)

    def zeros(self):
        return torch.zeros((2, *self.shape), dtype=self.cdtype, device=self.device)


# ====================================================================== Krylov solvers
@dataclass
class SolveInfo:
    converged: bool
    iters: int
    resid: float
    time_s: float
    history: list = field(default_factory=list)
    n_matvec: int = 0


def gmres(matvec: Callable, b: torch.Tensor, x0: Optional[torch.Tensor] = None, *, M: Optional[Callable] = None,
          tol: float = 1e-8, restart: int = 200, maxiter: int = 20000, verbose: int = 0,
          flexible: bool = False, zdtype=None) -> tuple:
    """Right-preconditioned (F)GMRES with restarts, CGS2 orthogonalisation, Givens least squares on the host.
    Solves A x = b to ||b - A x|| <= tol ||b||. Vectors of any shape (complex). Returns (x, SolveInfo).
    ``zdtype`` (FGMRES only, 2026-11-06): storage dtype of the preconditioned basis Z. complex64 is LOSSLESS with the complex64
    block preconditioners of this module (their output is complex64-valued, upcast), and cuts the basis memory from 32 to 24 B
    per unknown and restart step, i.e. a ~33 % longer restart in the same memory. The update dx = Z y is accumulated in
    b.dtype by row blocks. None (default) = b.dtype, the original code path."""
    import numpy as np
    t0 = time.time()
    shp = b.shape
    bn = float(b.norm())
    if bn == 0:
        return torch.zeros_like(b), SolveInfo(True, 0, 0.0, 0.0)
    x = torch.zeros_like(b) if x0 is None else x0.clone()
    n = b.numel()
    Mf = M if M is not None else (lambda v: v)
    hist = []
    it = 0
    nmv = 0
    if x0 is not None:
        r = b - matvec(x); nmv += 1
    else:
        r = b.clone()
    rn = float(r.norm())
    while rn > tol * bn and it < maxiter:
        m = min(restart, maxiter - it)
        V = torch.empty((m + 1, n), dtype=b.dtype, device=b.device)
        Z = torch.empty((m, n), dtype=(zdtype or b.dtype), device=b.device) if flexible else None
        H = np.zeros((m + 1, m), dtype=np.complex128)
        cs = [0j] * m; sn = [0j] * m
        g = [0j] * (m + 1); g[0] = complex(rn)
        V[0] = (r / rn).reshape(-1)
        j_done = 0
        for j in range(m):
            z = Mf(V[j].reshape(shp))
            if flexible:
                Z[j] = z.reshape(-1)
            w = matvec(z).reshape(-1); nmv += 1
            Vj = V[: j + 1]
            h = (Vj @ w.conj()).conj()                          # CGS2 (V^H w without a conjugated copy of V)
            w = w - h @ Vj
            h2 = (Vj @ w.conj()).conj()
            w = w - h2 @ Vj
            hn_t = w.norm()
            hc = torch.cat(((h + h2), hn_t.to(h.dtype)[None])).cpu().numpy()
            hn = float(hc[-1].real)
            if hn > 0:
                V[j + 1] = w / hn
            col = [complex(v) for v in hc]
            for i in range(j):                                  # previous Givens rotations
                t = cs[i] * col[i] + sn[i] * col[i + 1]
                col[i + 1] = -sn[i].conjugate() * col[i] + cs[i].conjugate() * col[i + 1]
                col[i] = t
            a_, b_ = col[j], col[j + 1]
            den = math.sqrt(abs(a_) ** 2 + abs(b_) ** 2)
            cs[j] = a_.conjugate() / den if den > 0 else 1.0 + 0j
            sn[j] = b_.conjugate() / den if den > 0 else 0j
            col[j] = cs[j] * a_ + sn[j] * b_
            col[j + 1] = 0j
            H[: j + 2, j] = col[: j + 2]
            g[j + 1] = -sn[j].conjugate() * g[j]
            g[j] = cs[j] * g[j]
            it += 1
            j_done = j + 1
            res = abs(g[j + 1]) / bn
            hist.append(res)
            if verbose and (it % verbose == 0):
                print(f"   [gmres] it {it:5d}  rel.res {res:.3e}  ({time.time()-t0:.1f}s)", flush=True)
            if res <= tol or hn == 0:
                break
        y = np.linalg.solve(np.triu(H[:j_done, :j_done]), np.array(g[:j_done]))
        y = torch.as_tensor(y, device=b.device).to(b.dtype)
        if flexible and Z.dtype != b.dtype:
            dx = torch.zeros(n, dtype=b.dtype, device=b.device)
            for i0 in range(0, j_done, 32):
                i1 = min(j_done, i0 + 32)
                dx += y[i0:i1] @ Z[i0:i1].to(b.dtype)
            dx = dx.reshape(shp)
        elif flexible:
            dx = (y @ Z[:j_done]).reshape(shp)
        else:
            dx = Mf((y @ V[:j_done]).reshape(shp))
        x = x + dx
        del V, Z
        r = b - matvec(x); nmv += 1
        rn = float(r.norm())
        if hist:
            hist[-1] = rn / bn                                    # true residual at restart
    if verbose:
        print(f"   [gmres] done: it {it}  true rel.res {rn/bn:.3e}  {time.time()-t0:.2f}s", flush=True)
    return x, SolveInfo(rn <= tol * bn, it, rn / bn, time.time() - t0, hist, nmv)


# ====================================================================== preconditioner
def probe_tridiag(op: LinearLLG, batch_log: bool = False):
    """Block-tridiagonal (in x) approximation of  Bhat = E^T L E / w  by periodic probing with period 3 in x and every
    (component, y) column separately: (3 * 2 * (ny+1)) applications of the real operator. Couplings beyond the
    nearest x-slices are folded into the band (exact at k_x = 0: the folded far-field demag keeps the uniform-mode
    frequency right), couplings inside a slice (all y, both components) are exact.
    Returns real blocks (Lb, Db, Ub), each (nxn, s, s) with s = 2 (ny+1); row/col index within a block = c*(ny+1) + j.
    Lb[i] couples x_{i-1}, Ub[i] couples x_{i+1} (Lb[0] = Ub[-1] = 0)."""
    nxn, nyn = op.shape
    s = 2 * nyn
    dev, dt = op.device, op.rdtype
    Db = torch.zeros((nxn, s, s), dtype=dt, device=dev)
    Lb = torch.zeros_like(Db); Ub = torch.zeros_like(Db)
    I = torch.arange(nxn, device=dev)
    for cx in range(3):
        sel = (I % 3) == cx
        # nearest same-colour source slice for every target slice
        src = cx + 3 * torch.round((I - cx).to(dt) / 3).long()
        ok = (src >= 0) & (src < nxn)
        d = (I - src)                                         # -1, 0, +1
        for c in range(2):
            for j in range(nyn):
                x = torch.zeros((2, nxn, nyn), dtype=dt, device=dev)
                x[c, sel, j] = 1.0
                y = op.from3(op.L3(op.to3(x))) / op.omega    # (2, nxn, nyn) real
                col = c * nyn + j
                yy = y.permute(1, 0, 2).reshape(nxn, s)      # row index c2*nyn + j2
                m0 = ok & (d == 0); mL = ok & (d == 1); mU = ok & (d == -1)
                Db[m0, :, col] = yy[m0]
                Lb[mL, :, col] = yy[mL]                      # target i, source i-1
                Ub[mU, :, col] = yy[mU]                      # target i, source i+1
    return Lb, Db, Ub


class BlockTridiagPrecond:
    """Exact solve of a block-tridiagonal system by block cyclic reduction (batched dense algebra on the GPU,
    O(log n) sequential levels). Used as the preconditioner  P = i I - Bhat_tridiag  (or its adjoint).
    Blocks are complex (n, s, s). ``dtype`` sets the working precision of the factors (complex64 is ample for a
    preconditioner and ~30x faster in FP32 on consumer GPUs)."""

    def __init__(self, Lb, Db, Ub, dtype=torch.complex64):
        self.dtype = dtype
        self.n, self.s = Db.shape[0], Db.shape[1]
        L, D, U = Lb.to(dtype), Db.to(dtype), Ub.to(dtype)
        self.levels = []
        eye = torch.eye(self.s, dtype=dtype, device=Db.device)
        while L.shape[0] > 1:
            n = L.shape[0]
            if n % 2 == 1:                                    # pad with a decoupled identity block
                z = torch.zeros((1, self.s, self.s), dtype=dtype, device=Db.device)
                L = torch.cat((L, z)); U = torch.cat((U, z)); D = torch.cat((D, eye[None]))
            Lo, Do, Uo = L[1::2], D[1::2], U[1::2]           # odd blocks (eliminated)
            Le, De, Ue = L[0::2], D[0::2], U[0::2]
            Doi = torch.linalg.inv(Do)
            z = torch.zeros_like(Doi[:1])
            Doi_l = torch.cat((z, Doi[:-1])); Lo_l = torch.cat((z, Lo[:-1])); Uo_l = torch.cat((z, Uo[:-1]))
            Al = Le @ Doi_l                                   # L_i D_{i-1}^{-1}
            Ar = Ue @ Doi                                     # U_i D_{i+1}^{-1}
            Dn = De - Al @ Uo_l - Ar @ Lo
            Ln = -(Al @ Lo_l)
            Un = -(Ar @ Uo)
            self.levels.append((n, Al, Ar, Doi, Lo, Uo))
            L, D, U = Ln, Dn, Un
        self.Dfin = torch.linalg.inv(D[0])

    def solve(self, r: torch.Tensor) -> torch.Tensor:
        """r: (n, s) complex -> x: (n, s)."""
        rdt = r.dtype
        r = r.to(self.dtype)
        stack = []
        for (n, Al, Ar, Doi, Lo, Uo) in self.levels:
            if r.shape[0] % 2 == 1:
                r = torch.cat((r, torch.zeros_like(r[:1])))
            ro, re = r[1::2], r[0::2]
            ro_l = torch.cat((torch.zeros_like(ro[:1]), ro[:-1]))
            re = re - (Al @ ro_l[..., None])[..., 0] - (Ar @ ro[..., None])[..., 0]
            stack.append((n, ro))
            r = re
        x = (self.Dfin @ r[0])[None]
        for (n, Al, Ar, Doi, Lo, Uo), (n_, ro) in zip(reversed(self.levels), reversed(stack)):
            xe = x
            xe_r = torch.cat((xe[1:], torch.zeros_like(xe[:1])))
            xo = (Doi @ (ro - (Lo @ xe[..., None])[..., 0] - (Uo @ xe_r[..., None])[..., 0])[..., None])[..., 0]
            x = torch.stack((xe, xo), 1).reshape(-1, self.s)[:n]
        return x.to(rdt)


class BlockThomasPrecond:
    """Sequential block-LU (Thomas) factorisation of the block-tridiagonal P = Lam Ups, Lam = lower bidiagonal (diag S_i,
    sub L_i), Ups = upper bidiagonal (diag I, super G_i = S_i^{-1} U_i), S_0 = D_0, S_i = D_i - L_i G_{i-1}.
    Memory ~ 2 n s^2 (complex ``dtype``) + n s^2 (L, real ``ldtype``); the same factors solve P (``solve``) and P^H
    (``solve_h``: Ups^H w = v, Lam^H z = w). The recurrence runs in complex128; storage may be complex64.
    Input: real probe blocks (Lb, Db, Ub) of Bhat; P = i I - Bhat_tridiag (D = iI - Db, L = -Lb, U = -Ub).
    ``shift`` > 0 adds artificial damping to the preconditioner only, P = (i + shift) I - Bhat_tridiag (0: exact band)."""

    def __init__(self, Lb, Db, Ub, dtype=torch.complex64, ldtype=torch.float32, work_dtype=torch.complex128,
                 shift: float = 0.0):
        n, s = Db.shape[0], Db.shape[1]
        self.n, self.s, self.dtype = n, s, dtype
        dev = Db.device
        self.Sinv = torch.empty((n, s, s), dtype=dtype, device=dev)
        self.G = torch.empty((n, s, s), dtype=dtype, device=dev)
        self.L = (-Lb).to(ldtype)
        wd = work_dtype
        rd = torch.float64 if wd == torch.complex128 else torch.float32
        eye = torch.eye(s, dtype=wd, device=dev)
        Gp = None
        for i in range(n):
            Si = (1j + shift) * eye - Db[i].to(rd)
            if i > 0:
                Si = Si + Lb[i].to(rd).to(wd) @ Gp
            Sinv = torch.linalg.inv(Si)
            Gi = -(Sinv @ Ub[i].to(rd).to(wd))
            self.Sinv[i] = Sinv.to(dtype)
            self.G[i] = Gi.to(dtype)
            Gp = Gi
        del Gp

    def _Lmul(self, i, v, transpose=False):
        """L_i v (or L_i^T v) for real L_i and complex v, as one real matmul on (s, 2) views."""
        Li = self.L[i].T if transpose else self.L[i]
        vr = torch.view_as_real(v)
        return torch.view_as_complex((Li @ vr.to(Li.dtype)).to(vr.dtype).contiguous())

    def solve(self, r):
        rdt = r.dtype
        r = r.to(self.dtype)
        n = self.n
        y = torch.empty_like(r)
        prev = None
        for i in range(n):
            ri = r[i] if prev is None else r[i] - self._Lmul(i, prev)
            prev = self.Sinv[i] @ ri
            y[i] = prev
        nxt = y[n - 1]
        for i in range(n - 2, -1, -1):
            nxt = y[i] - self.G[i] @ nxt
            y[i] = nxt
        return y.to(rdt)

    def solve_h(self, v):
        """P^H z = v  with P^H = Ups^H Lam^H  (L real: L^H = L^T)."""
        rdt = v.dtype
        v = v.to(self.dtype)
        n = self.n
        w = torch.empty_like(v)
        # A^H u computed as conj(A^T conj(u)): a transposed view is a plain GEMV, .mH materialises the conjugate (~30% slower)
        prev = v[0]
        w[0] = prev
        for i in range(1, n):
            prev = v[i] - (self.G[i - 1].T @ prev.conj_physical()).conj_physical()
            w[i] = prev
        nxt = (self.Sinv[n - 1].T @ w[n - 1].conj_physical()).conj_physical()
        w[n - 1] = nxt
        for i in range(n - 2, -1, -1):
            nxt = (self.Sinv[i].T @ (w[i] - self._Lmul(i + 1, nxt, transpose=True)).conj_physical()).conj_physical()
            w[i] = nxt
        return w.to(rdt)


class _AdjView:
    def __init__(self, th):
        self.th = th

    def solve(self, v):
        return self.th.solve_h(v)


class TridiagPreconditioner:
    """Preconditioner for A_s = i I - Bhat (and its adjoint) from probed block-tridiagonal blocks (Lb, Db, Ub real).
    method 'bcr'   : block cyclic reduction, complex128, separate factorisation for the adjoint (narrow meshes);
    method 'thomas': sequential block LU, complex64 storage, one factorisation shared with the adjoint (wide meshes).
    'auto' picks bcr when its estimated memory is below ``mem_budget_gb``.
    Vector layout (2, nxn, nyn) <-> slice-major (nxn, 2*nyn)."""

    def __init__(self, op, blocks=None, dtype=None, adjoint: bool = True, method: str = "auto",
                 mem_budget_gb: float = 6.0, keep_blocks: bool = False, work_dtype=torch.complex64, shift: float = 0.0):
        t0 = time.time()
        if blocks is None:
            blocks = op.probe_tridiag() if hasattr(op, "probe_tridiag") else probe_tridiag(op)
        Lb, Db, Ub = blocks
        if Db.is_cuda:
            torch.cuda.synchronize()
        self.t_probe = time.time() - t0
        t0 = time.time()
        n, s = Db.shape[0], Db.shape[1]
        dtype = dtype or torch.complex64          # use flexible GMRES with complex64 factors (rounding -> non-constant M)
        esz = 16 if dtype == torch.complex128 else 8
        bcr_gb = 5.2 * n * s * s * esz / 1e9 * (2 if adjoint else 1) + 3 * n * s * s * 16 / 1e9
        if method == "auto":
            method = "bcr" if bcr_gb <= mem_budget_gb else "thomas"
        if shift and method != "thomas":
            raise ValueError("preconditioner shift is implemented for method 'thomas' only")
        self.method = method
        if method == "bcr":
            eye = torch.eye(s, dtype=torch.complex128, device=Db.device)
            D = 1j * eye[None] - Db.to(torch.complex128)
            L = -Lb.to(torch.complex128); U = -Ub.to(torch.complex128)
            self.fwd = BlockTridiagPrecond(L, D, U, dtype=dtype)
            self.adj = None
            if adjoint:                                       # P^H: block (i,j) -> (P_{j,i})^H
                DH = D.conj().transpose(1, 2)
                LH = torch.cat((torch.zeros_like(U[:1]), U[:-1])).conj().transpose(1, 2)
                UH = torch.cat((L[1:], torch.zeros_like(L[:1]))).conj().transpose(1, 2)
                del D, L, U
                self.adj = BlockTridiagPrecond(LH, DH, UH, dtype=dtype)
        else:
            self.fwd = BlockThomasPrecond(Lb, Db, Ub, dtype=dtype, work_dtype=work_dtype, shift=shift)
            self.adj = _AdjView(self.fwd)
        self.dtype = dtype
        self.blocks = (Lb, Db, Ub) if keep_blocks else None
        if Db.is_cuda:
            torch.cuda.synchronize()
        self.t_factor = time.time() - t0
        self.nyn = op.shape[1]

    def _apply(self, solver, v):
        nxn = v.shape[1]
        r = v.permute(1, 0, 2).reshape(nxn, -1)
        x = solver.solve(r)
        return x.reshape(nxn, 2, self.nyn).permute(1, 0, 2).contiguous()

    def __call__(self, v):
        return self._apply(self.fwd, v)

    def H(self, v):
        return self._apply(self.adj, v)


# ====================================================================== fast planar operator (m0 = +-z)
class PlanarField:
    """In-plane (x, y) block of NeuralMag's exchange + demag field for in-plane nodal fields, batched and real.
    Input  X: (B, 2, nx+1, ny+1) real (components x, y);  output: (B, 2, nx+1, ny+1) real.
    Same discretisation as NeuralMag (Q1 FEM exchange with lumped mass, cell-averaged FFT demag with the Newell tensor,
    Ms*rho-weighted cell->node projection), rho explicit (differentiable)."""

    def __init__(self, state):
        import numpy as np
        gen = state.h_exchange.func.__globals__                     # NeuralMag generated exchange module
        dxt = state.dx.tensor if hasattr(state.dx, "tensor") else torch.as_tensor(state.dx)
        dx0, dx1, dx2 = (float(dxt[0]), float(dxt[1]), float(dxt[2]))
        vol = dx0 * dx1 * dx2
        self.M0 = (vol / dx0 ** 2) * gen["_p0n"] + (vol / dx1 ** 2) * gen["_p1n"]   # (4, 4) numpy
        self.PBAR = np.asarray(gen["_t0_PBARn"], dtype=float)                       # (4,)
        self.vol = vol
        ff = FastField(state)
        self.nx, self.ny = ff.nx, ff.ny
        self.Ms = ff.Ms
        A = state.material.A
        A = A.tensor if hasattr(A, "tensor") else torch.as_tensor(A, dtype=self.Ms.dtype, device=self.Ms.device)
        self.A = A.reshape(self.nx, self.ny) if A.numel() == self.nx * self.ny else A.reshape(-1)[0].expand(self.nx, self.ny)
        N = ff.N
        self.Nxy = torch.stack((torch.stack((N[0, 0], N[0, 1])), torch.stack((N[1, 0], N[1, 1]))))   # (2, 2, 2nx, ny+1)
        self.Nzz = N[2, 2]
        self.ff3 = ff
        self.mu0 = 1.25663706127e-06        # the literal in NeuralMag's generated exchange code (not 4 pi 1e-7)
        self._cache_rho = None

    @staticmethod
    def _c2n(c):
        P = torch.nn.functional.pad
        return P(c, [0, 1, 0, 1]) + P(c, [1, 0, 0, 1]) + P(c, [0, 1, 1, 0]) + P(c, [1, 0, 1, 0])

    def coeffs(self, rho):
        """rho-dependent weights: exchange cell weight 2A rho, exchange node mass, demag cell weight rho Ms, node mass."""
        wex = 2.0 * self.A * rho
        P = self.PBAR
        massc = self.vol * (-self.mu0) * self.Ms * rho
        P_ = torch.nn.functional.pad
        mex = (P_(massc * P[0], [0, 1, 0, 1]) + P_(massc * P[1], [1, 0, 0, 1]) + P_(massc * P[2], [0, 1, 1, 0])
               + P_(massc * P[3], [1, 0, 1, 0]))
        wd = rho * self.Ms
        md = self._c2n(wd)
        return wex, mex, wd, md

    def __call__(self, X, rho, coeffs=None):
        c = self.coeffs(rho) if coeffs is None else coeffs
        wex, mex, wd, md = c[:4]
        wdp, mdp = (c[4], c[5]) if len(c) > 4 else (wd, md)      # node-projection weights (frozen variant)
        nx, ny = self.nx, self.ny
        # ---- exchange (per component scalar stencil), corner order (i,j),(i,j+1),(i+1,j),(i+1,j+1)
        f = (X[..., :-1, :-1], X[..., :-1, 1:], X[..., 1:, :-1], X[..., 1:, 1:])
        M0 = self.M0
        P_ = torch.nn.functional.pad
        pads = ([0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0])
        hex_ = 0
        for a in range(4):
            Ca = M0[a, 0] * f[0] + M0[a, 1] * f[1] + M0[a, 2] * f[2] + M0[a, 3] * f[3]
            hex_ = hex_ + P_(wex * Ca, pads[a])
        hex_ = hex_ / mex
        # ---- demag (in-plane block)
        Vc = 0.25 * (f[0] + f[1] + f[2] + f[3])                      # (B, 2, nx, ny)
        F = torch.fft.rfftn(wd * Vc, s=(2 * nx, 2 * ny), dim=(-2, -1))
        N = self.Nxy if X.dtype == self.Nxy.dtype else self._N_as(X.dtype)
        Hf = torch.stack((N[0, 0] * F[:, 0] + N[0, 1] * F[:, 1], N[1, 0] * F[:, 0] + N[1, 1] * F[:, 1]), 1)
        Hc = torch.fft.irfftn(Hf, s=(2 * nx, 2 * ny), dim=(-2, -1))[..., :nx, :ny]
        hd = self._c2n(wdp * Hc) / mdp
        return hex_ + hd

    def _N_as(self, dtype):
        if not hasattr(self, "_Ncache") or self._Ncache.dtype != dtype:
            self._Ncache = self.Nxy.to(dtype)
        return self._Ncache

    def T(self, Y, rho, coeffs=None):
        """Exact transpose of __call__ (Euclidean inner product), batched real (B, 2, nx+1, ny+1).
        exchange h = S X / mex with S symmetric -> h^T Y = S (Y / mex);  demag h = Dn C Dc X with
        Dc X = wd * avg4(X), C symmetric (Newell tensor), Dn h = c2n(wd h)/md  ->  h^T = Dc^T C Dn^T,
        Dn^T Y = wd * gather4(Y / md),  Dc^T Z = 0.25 * c2n(wd Z)."""
        wex, mex, wd, md = self.coeffs(rho) if coeffs is None else coeffs
        nx, ny = self.nx, self.ny
        P_ = torch.nn.functional.pad
        pads = ([0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0], [1, 0, 1, 0])
        Ye = Y / mex
        f = (Ye[..., :-1, :-1], Ye[..., :-1, 1:], Ye[..., 1:, :-1], Ye[..., 1:, 1:])
        M0 = self.M0
        hex_ = 0
        for a in range(4):
            Ca = M0[a, 0] * f[0] + M0[a, 1] * f[1] + M0[a, 2] * f[2] + M0[a, 3] * f[3]
            hex_ = hex_ + P_(wex * Ca, pads[a])
        Yd = Y / md
        Zc = wd * (Yd[..., :-1, :-1] + Yd[..., :-1, 1:] + Yd[..., 1:, :-1] + Yd[..., 1:, 1:])
        F = torch.fft.rfftn(Zc, s=(2 * nx, 2 * ny), dim=(-2, -1))
        N = self.Nxy
        Hf = torch.stack((N[0, 0] * F[:, 0] + N[1, 0] * F[:, 1], N[0, 1] * F[:, 0] + N[1, 1] * F[:, 1]), 1)
        Hc = torch.fft.irfftn(Hf, s=(2 * nx, 2 * ny), dim=(-2, -1))[..., :nx, :ny]
        hd = 0.25 * self._c2n(wd * Hc)
        return hex_ + hd

    def static_hz(self, rho, mz=1.0, rho_proj=None):
        """z component of exchange + demag for m0 = mz * z (exchange of a uniform field is 0). ``rho_proj``: density
        used in the cell->node projection weights (default rho; NeuralMag freezes it at registration)."""
        nx, ny = self.nx, self.ny
        rp = rho if rho_proj is None else rho_proj
        w = rho * self.Ms
        src = torch.zeros((1, 3, nx, ny), dtype=rho.dtype, device=rho.device)
        src = src + torch.stack((0 * w, 0 * w, mz * w))[None]
        F = torch.fft.rfftn(src, s=(2 * nx, 2 * ny), dim=(-2, -1))
        N = self.ff3.N
        Hz = N[2, 0] * F[:, 0] + N[2, 1] * F[:, 1] + N[2, 2] * F[:, 2]
        hz = torch.fft.irfftn(Hz, s=(2 * nx, 2 * ny), dim=(-2, -1))[0, :nx, :ny]
        wp = rp * self.Ms
        return self._c2n(wp * hz) / self._c2n(wp)


class PlanarLLG:
    """Fast linearised-LLG operator for m0 = s z (s = +-1 everywhere; FVMSW films). Tangent basis e1 = x, e2 = y for
    s = +1 (e2 = m0 x e1 = s y in general).  E^T L E x = -g (J - a)(H_t x - p x),  p = h0 . m0,  J(a, b) = (-b, a).
    Complex vectors are (2, nx+1, ny+1) complex;  A_s = (i w - E^T L E)/w.  Drive phasor: H = mask_cos - i mask_sin."""

    def __init__(self, state, alpha: torch.Tensor, h_bias, omega: float, rho: Optional[torch.Tensor] = None,
                 m0: Optional[torch.Tensor] = None, field: Optional[PlanarField] = None):
        m0 = (state.m.tensor if m0 is None else m0).detach()
        s = m0[..., 2]
        if not (float((m0[..., :2].abs()).max()) == 0.0 and bool(((s.abs() - 1).abs() < 1e-12).all())):
            raise ValueError("PlanarLLG needs m0 = +-z exactly (use LinearLLG for tilted equilibria)")
        self.sgn = float(s.reshape(-1)[0])
        assert bool((s == self.sgn).all()), "mixed +-z equilibria not supported"
        self.state = state
        self.F = PlanarField(state) if field is None else field
        self.shape = tuple(m0.shape[:2])
        self.device, self.rdtype = m0.device, m0.dtype
        self.cdtype = torch.complex128
        self.alpha = alpha.to(self.rdtype).reshape(self.shape)
        self.g = GAMMA_PRIME / (1.0 + self.alpha ** 2)
        self.omega = float(omega)
        hb = torch.as_tensor(h_bias, dtype=self.rdtype, device=self.device).reshape(-1)
        self.hbz = float(hb[2])
        self.n = 2 * self.shape[0] * self.shape[1]
        self.set_rho(state.rho.tensor if rho is None else rho)
        self.n_matvec = 0
        self.n_rmatvec = 0

    # ------------------------------------------------------------------ setup
    def p_of(self, rho, rho_proj=None):
        """p = h0 . m0 = s (h_bias,z + h_demag,z[s z])."""
        return self.sgn * (self.hbz + self.F.static_hz(rho, self.sgn, rho_proj))

    def set_rho(self, rho):
        self.rho = rho
        rd = rho.detach()
        self.coef = self.F.coeffs(rd)
        self.p = self.p_of(rd)

    # ------------------------------------------------------------------ basis (e1 = x, e2 = s y)
    def _to_xy(self, X):            # tangent comps -> cartesian (x, y) comps
        return X if self.sgn > 0 else torch.stack((X[..., 0, :, :], -X[..., 1, :, :]), -3)

    _from_xy = _to_xy               # involution

    def Ht(self, X, rho=None, coef=None):
        """Tangent-projected field operator on real batched X (B, 2, nxn, nyn)."""
        if rho is None:
            rho, coef = self.rho.detach(), self.coef
        return self._from_xy(self.F(self._to_xy(X), rho, coef))

    # ------------------------------------------------------------------ real operator Bhat = E^T L E / w
    def B_real(self, X, rho=None, coef=None, p=None):
        """Bhat X for real batched X (B, 2, nxn, nyn):  -(g/w)(J - a)(H_t X - p X)."""
        p = self.p if p is None else p
        q = self.Ht(X, rho, coef) - p * X
        Jq = torch.stack((-q[:, 1], q[:, 0]), 1)
        return -(self.g / self.omega) * (Jq - self.alpha * q)

    def BT_real(self, Y):
        """Bhat^T Y (exact transpose):  Bhat^T = -(H_t^T - p)(J^T - a) g/w,  J^T = -J;  H_t^T via autograd VJP."""
        w = (self.g / self.omega) * Y
        Jtw = torch.stack((w[:, 1], -w[:, 0]), 1)          # J^T w = (w2, -w1)
        z = Jtw - self.alpha * w
        return -(self.HtT(z) - self.p * z)

    def HtT(self, Z):
        """Transpose of the (linear) tangent field operator (explicit; ``HtT_vjp`` is the autograd reference)."""
        return self._from_xy(self.F.T(self._to_xy(Z), self.rho.detach(), self.coef))

    def HtT_vjp(self, Z):
        with torch.enable_grad():
            X = torch.zeros_like(Z).requires_grad_(True)
            out = self.Ht(X)
            (g,) = torch.autograd.grad(out, X, grad_outputs=Z)
        return g

    # ------------------------------------------------------------------ complex system
    @staticmethod
    def _c2r(x):        # (2, nxn, nyn) complex -> (2, 2, nxn, nyn) real  [re, im] batch
        return torch.stack((x.real, x.imag))

    @staticmethod
    def _r2c(X):
        return torch.complex(X[0], X[1])

    def matvec(self, x):
        self.n_matvec += 1
        return 1j * x - self._r2c(self.B_real(self._c2r(x)))

    def rmatvec(self, y):
        self.n_rmatvec += 1
        return -1j * y - self._r2c(self.BT_real(self._c2r(y)))

    def drive_rhs(self, mask_cos, mask_sin):
        """b_s = E^T G(H)/w,  G(H) = -g [m0 x H + a m0 x (m0 x H)].  Tangent part of H: Ht = (H.e1, H.e2);
        m0 x (Ht1 e1 + Ht2 e2) = Ht1 e2 - Ht2 e1 = J Ht;  m0 x (m0 x H) = -Ht  ->  b = -(g/w)(J - a) Ht."""
        H = torch.complex(mask_cos.to(self.rdtype), -mask_sin.to(self.rdtype))       # (nxn, nyn, 3)
        Ht = torch.stack((H[..., 0], self.sgn * H[..., 1]), 0)
        JH = torch.stack((-Ht[1], Ht[0]), 0)
        return -(self.g / self.omega) * (JH - self.alpha * Ht)

    frozen_projection = False   # True: mimic NeuralMag's demag cell->node weights bound at registration (no d/drho)

    def residual_param(self, x, b, rho):
        """r(rho) = b - A_s(rho) x  (x, b frozen); differentiable in rho through H_t and p.
        With ``frozen_projection`` the demag cell->node projection weights are treated as constants (what NeuralMag's
        torchdiffeq adjoint differentiates when rho is a design function registered before DemagField)."""
        coef = self.F.coeffs(rho)
        if self.frozen_projection:
            wex, mex, wd, md = coef
            coef = (wex, mex, wd, md, wd.detach(), md.detach())
            p = self.p_of(rho, rho_proj=rho.detach())
        else:
            p = self.p_of(rho)
        X = self._c2r(x.detach())
        BX = self._r2c(self.B_real(X, rho=rho, coef=coef, p=p))
        return b.detach() - (1j * x.detach() - BX)

    def full(self, x):
        """tangent solution -> complex Cartesian (nxn, nyn, 3) phasor M (M_z = 0 to first order)."""
        xy = self._to_xy(x)
        return torch.stack((xy[0], xy[1], torch.zeros_like(xy[0])), -1)

    def zeros(self):
        return torch.zeros((2, *self.shape), dtype=self.cdtype, device=self.device)

    # ------------------------------------------------------------------ probing (batched)
    def probe_tridiag(self, batch: int = 64, store_dtype=None, probe_dtype=torch.float32):
        """Block-tridiagonal-in-x approximation of Bhat by periodic probing (period 3 in x, every (comp, y) column).
        See ``probe_tridiag`` for the folding rule. Returns real (Lb, Db, Ub), (nxn, s, s), s = 2 nyn."""
        nxn, nyn = self.shape
        s = 2 * nyn
        dev, dt = self.device, self.rdtype
        if store_dtype is None:                                  # FP32 storage when FP64 blocks would exceed ~3 GB
            store_dtype = dt if 3 * nxn * s * s * 8 < 3e9 else torch.float32
        Db = torch.zeros((nxn, s, s), dtype=store_dtype, device=dev)
        Lb = torch.zeros_like(Db); Ub = torch.zeros_like(Db)
        I = torch.arange(nxn, device=dev)
        pd = probe_dtype or dt                                   # probing precision (FP32: ~30x faster FFTs on consumer GPUs;
        coef = tuple(c.to(pd) for c in self.coef)                #  the preconditioner only needs ~1e-6 relative accuracy)
        rho_p, p_p, g_p, a_p = self.rho.detach().to(pd), self.p.to(pd), self.g.to(pd), self.alpha.to(pd)

        def Bp(X):
            q = self._from_xy(self.F(self._to_xy(X), rho_p, coef)) - p_p * X
            Jq = torch.stack((-q[:, 1], q[:, 0]), 1)
            return -(g_p / self.omega) * (Jq - a_p * q)
        for cx in range(3):
            src = cx + 3 * torch.round((I - cx).to(dt) / 3).long()
            ok = (src >= 0) & (src < nxn)
            d = I - src
            m0_ = ok & (d == 0); mL = ok & (d == 1); mU = ok & (d == -1)
            sel = (I % 3) == cx
            for c0 in range(0, s, batch):                         # columns col = c*nyn + j, batched
                cols = torch.arange(c0, min(c0 + batch, s), device=dev)
                X = torch.zeros((cols.numel(), 2, nxn, nyn), dtype=pd, device=dev)
                X[torch.arange(cols.numel(), device=dev)[:, None], (cols // nyn)[:, None], I[sel][None, :],
                  (cols % nyn)[:, None]] = 1.0
                Y = Bp(X)                                            # (b, 2, nxn, nyn)
                yy = Y.permute(2, 1, 3, 0).reshape(nxn, s, cols.numel()).to(store_dtype)   # (slice, row, col)
                Db[m0_, :, c0:c0 + cols.numel()] = yy[m0_]
                Lb[mL, :, c0:c0 + cols.numel()] = yy[mL]
                Ub[mU, :, c0:c0 + cols.numel()] = yy[mU]
                del X, Y, yy
        return Lb, Db, Ub


# ====================================================================== differentiable solve
def default_restart(n_complex: int, budget_gb: float = 5.0, cap: int = 500, flexible: bool = True) -> int:
    """GMRES restart length that fits the Krylov basis (V, and Z for flexible GMRES) in ``budget_gb``. Restarted GMRES
    stagnates badly on these indefinite systems when the restart is shorter than the iteration count (demux 2.8 GHz:
    ~290 iterations unrestarted, 1599 with restart 200), so use the largest affordable value."""
    per = n_complex * 16 * (2 if flexible else 1)
    return int(max(50, min(cap, budget_gb * 1e9 // per)))


class FDSolve(torch.autograd.Function):
    """x = A_s(rho)^{-1} b, differentiable w.r.t. rho by the adjoint method.

    forward : GMRES on A_s x = b with the right preconditioner ``P`` (callable; ``P.H`` its adjoint).
    backward: GMRES on A_s^H lam = gx (gx = torch's complex gradient dJ/dRe x + i dJ/dIm x), then
              dJ/drho = d/drho Re< lam, b - A_s(rho) x >  with x, lam frozen (one reverse pass through the operator).
    Usage:  x = FDSolve.apply(rho, op, b, P, opts)   with  op.set_rho(rho.detach()) done beforehand.
    ``opts``: dict(tol, restart, maxiter, stats) -- ``stats`` (a dict) receives iteration counts and timings."""

    @staticmethod
    def forward(ctx, rho, op, b, P, opts):
        tol = opts.get("tol", 1e-8); rs = opts.get("restart") or default_restart(op.n); mi = opts.get("maxiter", 5000)
        t0 = time.time()
        x, info = gmres(op.matvec, b, M=P, tol=tol, restart=rs, maxiter=mi, x0=opts.get("x0"),
                        flexible=opts.get("flexible", True))
        st = opts.get("stats")
        if st is not None:
            st.update(fwd_iters=info.iters, fwd_resid=info.resid, fwd_time=time.time() - t0)
        ctx.op, ctx.P, ctx.opts = op, P, opts
        ctx.save_for_backward(rho, b, x)
        return x

    @staticmethod
    def backward(ctx, gx):
        rho, b, x = ctx.saved_tensors
        op, P, opts = ctx.op, ctx.P, ctx.opts
        tol = opts.get("adj_tol", opts.get("tol", 1e-8)); rs = opts.get("restart") or default_restart(op.n)
        mi = opts.get("maxiter", 5000)
        t0 = time.time()
        lam, info = gmres(op.rmatvec, gx.contiguous(), M=getattr(P, "H", None), tol=tol, restart=rs, maxiter=mi,
                          flexible=opts.get("flexible", True))
        t1 = time.time()
        with torch.enable_grad():
            r_ = rho.detach().requires_grad_(True)
            r = op.residual_param(x, b, r_)
            s = (lam.conj() * r).real.sum()
            (g,) = torch.autograd.grad(s, r_)
        st = opts.get("stats")
        if st is not None:
            st.update(adj_iters=info.iters, adj_resid=info.resid, adj_time=t1 - t0, vjp_time=time.time() - t1)
        if opts.get("release", False):          # drop the operator/preconditioner (CUDA-graph pools) once used
            ctx.op = ctx.P = None
        return g, None, None, None, None




# ====================================================================== CUDA-graph acceleration
class GraphFn:
    """Capture a fixed-shape, sync-free tensor function y = fn(x) into a CUDA graph and replay it (removes the kernel
    launch overhead that dominates the small-grid operator and the sequential Thomas sweeps). Falls back to eager
    execution on CPU tensors or if capture fails."""

    def __init__(self, fn, example: torch.Tensor, warmup: int = 2):
        self.fn = fn
        self.graph = None
        if not example.is_cuda:
            return
        try:
            self.x = example.detach().clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(warmup):
                    self.y = fn(self.x)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g), torch.no_grad():
                self.y = fn(self.x)
            self.graph = g
        except Exception as e:                                   # pragma: no cover
            print(f"[GraphFn] capture failed ({e!r}); eager fallback", flush=True)
            self.graph = None

    def __call__(self, x):
        if self.graph is None:
            return self.fn(x)
        self.x.copy_(x)
        self.graph.replay()
        return self.y.clone()


def graphed(op, P=None):
    """Return graph-captured (matvec, rmatvec, P, P.H) callables for a PlanarLLG/LinearLLG operator and a
    TridiagPreconditioner (vectors (2, nxn, nyn) complex128)."""
    z = op.zeros()
    mv = GraphFn(op.matvec, z)
    rmv = GraphFn(op.rmatvec, z)
    out = {"matvec": mv, "rmatvec": rmv}
    if P is not None:
        pf = GraphFn(P, z)
        ph = GraphFn(P.H, z) if getattr(P, "adj", None) is not None else None

        class _P:
            def __call__(self, v):
                return pf(v)

            def H(self, v):
                return ph(v)
        out["P"] = _P()
    return out
