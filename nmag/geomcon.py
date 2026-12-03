"""Minimum length scale by GEOMETRIC CONSTRAINTS (Zhou, Lazarov, Wang, Sigmund, CMAME 293 (2015) 266-282).

Three-field chain on the density: design field rho (sigmoid of the level set) -> filtered field rt = hat(cone)-filter
of radius R -> physical field rb = tanh projection at eta_i = 0.5 (STE-hard in the physics).  Two structural
indicators mark the inflection regions of rt,  I_s = rb * exp(-c |grad rt|^2)  and  I_v = (1 - rb) * exp(-c |grad rt|^2)
(paper eqs. 8-9), and the two constraints (eqs. 10-12)
        g_s = sum_i I_s,i [min(rt_i - eta_e, 0)]^2 <= eps      (solid inflection regions must sit above eta_e)
        g_v = sum_i I_v,i [min(eta_d - rt_i, 0)]^2 <= eps      (void  inflection regions must sit below eta_d)
force every ridge of the filtered field above eta_e and every valley below eta_d, which (Wang et al. 2011) fixes a
minimum length scale of the blueprint set by R and (eta_d, eta_e).  Here they enter the objective as a ramped penalty
GC_W * (g_s + g_v) (per-cell SUM over the design region, not the paper's mean, so one violating ridge cell weighs
~(0.5 - eta_e)^2).  c = r^4 (r = R in cells) as the paper prescribes.  All torch, differentiable, no extra solves.

eta_for_feature(b, r): the cone-filter value on the ridge of a straight strip of width b (cells) -- a strip narrower
than b has ridge value < eta_e = F(b/2), so choosing eta_e = F(b_min/2) (and eta_d = 1 - eta_e by solid/void symmetry
of the linear filter) is what makes b_min the minimum feature of both phases.  Computed numerically.
"""
import math
import numpy as np
import torch
import torch.nn.functional as Fn


def cone_kernel(r_cells, device, dtype=torch.float64):
    rr = int(math.ceil(r_cells))
    gy, gx = torch.meshgrid(torch.arange(-rr, rr + 1, dtype=dtype, device=device),
                            torch.arange(-rr, rr + 1, dtype=dtype, device=device), indexing="ij")
    w = torch.clamp(1.0 - torch.sqrt(gx ** 2 + gy ** 2) / r_cells, min=0.0)
    return (w / w.sum())[None, None], rr


def hat_filter(field2d, kernel, pad):
    x = Fn.pad(field2d[None, None], (pad,) * 4, mode="replicate")
    return Fn.conv2d(x, kernel)[0, 0]


def project(rt, beta, eta=0.5):
    """tanh projection (paper eq. 7)."""
    te = math.tanh(beta * eta); t1 = math.tanh(beta * (1.0 - eta))
    return (te + torch.tanh(beta * (rt - eta))) / (te + t1)


def grad_sq(rt):
    """|grad rt|^2 by central differences, per-cell units (paper: per element)."""
    gx = torch.zeros_like(rt); gy = torch.zeros_like(rt)
    gx[1:-1, :] = 0.5 * (rt[2:, :] - rt[:-2, :]); gy[:, 1:-1] = 0.5 * (rt[:, 2:] - rt[:, :-2])
    return gx ** 2 + gy ** 2


def constraints(rt, rb, c, eta_e, eta_d, mask):
    """Returns (g_s, g_v) as per-cell SUMS over `mask` (design region), plus the indicator fields."""
    e = torch.exp(-c * grad_sq(rt))
    I_s = rb * e; I_v = (1.0 - rb) * e
    g_s = (mask * I_s * torch.clamp(rt - eta_e, max=0.0) ** 2).sum()
    g_v = (mask * I_v * torch.clamp(eta_d - rt, max=0.0) ** 2).sum()
    return g_s, g_v, I_s, I_v


def eta_for_feature(b_cells, r_cells, n=4001):
    """Ridge value of the 2D cone filter (radius r) on an infinite straight solid strip of width b (cells)."""
    a = 0.5 * b_cells
    # integrate w(x,y) = max(0, 1 - sqrt(x^2+y^2)/r) over |x| <= a, all y; normalise by the full cone volume pi r^2 / 3
    xs = np.linspace(-a, a, n); h = xs[1] - xs[0] if n > 1 else 2 * a
    col = np.zeros_like(xs)
    for i, x in enumerate(xs):
        if abs(x) >= r_cells:
            continue
        ymax = math.sqrt(r_cells ** 2 - x ** 2)
        ys = np.linspace(-ymax, ymax, 801)
        col[i] = np.trapezoid(np.clip(1.0 - np.sqrt(x ** 2 + ys ** 2) / r_cells, 0, None), ys)
    return float(np.trapezoid(col, xs) / (math.pi * r_cells ** 2 / 3.0))


if __name__ == "__main__":
    # (1) eta_e for a 2-cell (40 nm @ dx 20) minimum feature vs filter radius
    for r in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
        print(f"r={r:.1f} cells: eta_e(b=2)={eta_for_feature(2, r):.3f}  eta_e(b=3)={eta_for_feature(3, r):.3f}  c=r^4={r**4:.0f}")
    # (2) discrete table: a design strip of width w (cells) -> ridge value of rt and BLUEPRINT width (rt >= 0.5), per r.
    #     eta_e must be chosen as the ridge value of the narrowest design strip whose blueprint is still >= b_min cells.
    dev = torch.device("cpu")
    for r in (2.5, 3.0, 3.5, 4.0):
        K, pad = cone_kernel(r, dev); c = r ** 4
        print(f"--- r={r} cells (c={c:.0f}):  w -> ridge / blueprint width  (solid strip | void gap)")
        for w in (1, 2, 3, 4, 5, 6):
            rho = torch.zeros(80, 80, dtype=torch.float64); lo = 40 - w // 2; rho[:, lo:lo + w] = 1.0
            rt = hat_filter(rho, K, pad); bw = int((rt[40] >= 0.5).sum())
            rhov = 1.0 - rho; rtv = hat_filter(rhov, K, pad); bwv = int((rtv[40] < 0.5).sum())
            print(f"    w={w}: ridge={float(rt[40].max()):.3f} blueprint={bw}  |  valley={float(rtv[40].min()):.3f} blueprint gap={bwv}")


# ----------------------------------------------------------------------------------------------------------
# Driver-side helper: one object per run that owns the filter kernel, thresholds, ramp and the certifier
# counters, so every legacy driver (run_triway / run_lpf / run_demux_repl / run_modesplit) shares one code path.
# ----------------------------------------------------------------------------------------------------------
class GeomConChain:
    """Three-field chain + Zhou constraints for the RBF level-set drivers (GEOMCON=1).

    density(phi, width, ste, binarize) -> psi on the FULL grid: sigmoid design field (design region only, leads
    fixed) -> cone filter (radius GC_R_NM) -> tanh projection at 0.5 (STE-hard / hard / soft). The caller composes
    rho = fixed_solid + design_mask * psi + eps outside, exactly as before.
    penalty(phi, width) -> (g_s, g_v) per-cell sums over the design region.  weight(step) -> ramped W.
    counts(binary) -> (plus-certifier count, TRUE 2x2 min-width count) for logging.
    Env: GC_R_NM (60) GC_ETA_E (0.54) GC_ETA_D (1-eta_e) GC_C (r^4) GC_BETA (32) GC_W (2) GC_START (0) GC_RAMP (5)."""

    def __init__(self, dxnm, fixed_solid, design_mask, device, tag="gc"):
        import os
        f = lambda n, d: float(os.environ.get(n, d)); i = lambda n, d: int(os.environ.get(n, d))
        self.dxnm = float(dxnm); self.R = f("GC_R_NM", 60.0) / self.dxnm
        self.eta_e = f("GC_ETA_E", 0.54); self.eta_d = f("GC_ETA_D", 1.0 - self.eta_e)
        self.c = f("GC_C", self.R ** 4); self.beta = f("GC_BETA", 32.0)
        # The indicators I_s / I_v (paper eqs. 8-9) assume a NEAR-BINARY physical field: under a soft projection (beta 4, the
        # cont-phase continuation) a sub-length-scale hole has a partial rb, so (1 - rb) fires across it and g_v becomes a
        # bulk term 1000x its sharp value.
        # So the constraint always sees the SHARP projection of the same filtered field (GC_BETA_C), whatever beta the physics uses.
        self.beta_c = f("GC_BETA_C", 32.0)
        self.W = f("GC_W", 2.0); self.start = i("GC_START", 0); self.ramp = i("GC_RAMP", 5)
        self.fixed_solid = fixed_solid; self.design_mask = design_mask
        self.kernel, self.pad = cone_kernel(self.R, device)
        self.tag = tag
        print(f"[{tag}] GEOMCON=1 (Zhou 2015 geometric constraints): R={self.R:.1f} cells ({self.R*self.dxnm:.0f}nm) c={self.c:.0f} "
              f"eta_e/eta_d={self.eta_e:.3f}/{self.eta_d:.3f} beta={self.beta:.0f} (indicators beta_c={self.beta_c:.0f}) W={self.W} start={self.start} ramp={self.ramp} "
              f"| conic filter on phi DROPPED (hat filter on rho takes its role)", flush=True)

    def weight(self, step):
        if step < self.start:
            return 0.0
        return self.W * min(1.0, (step - self.start + 1) / max(self.ramp, 1))

    def fields(self, phi, width):
        rho0 = self.fixed_solid + self.design_mask * torch.sigmoid(phi / width)
        rt = hat_filter(rho0, self.kernel, self.pad)
        return rt, project(rt, self.beta, 0.5)

    def density(self, phi, width, ste=False, binarize=False):
        rt, soft = self.fields(phi, width)
        hard = (rt >= 0.5).to(rt.dtype)
        return (soft + (hard - soft).detach()) if ste else (hard if binarize else soft)

    def penalty(self, phi, width):
        rt, _ = self.fields(phi, width)
        rb = project(rt, self.beta_c, 0.5)                               # sharp projection for the indicators (see __init__)
        g_s, g_v, _, _ = constraints(rt, rb, self.c, self.eta_e, self.eta_d, self.design_mask)
        return g_s, g_v

    def counts(self, binary_np):
        from scipy import ndimage
        from nmag import fabcurv, minwidth
        b = binary_np >= 0.5; se = fabcurv._disk(20.0 / self.dxnm)
        plus = int(sum(int((m & ~ndimage.binary_opening(m, structure=se, border_value=1)).sum()) for m in (b, ~b)))
        return plus, int(minwidth.violations(b).sum())
