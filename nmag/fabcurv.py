"""Piggott-et-al.-2017 curvature + gap/bridge fabrication constraint (Sci. Rep. 7:1786).

Following Piggott et al. (2017):
enforce a minimum radius of curvature 1/kappa0 by evolving the level set phi with

    phi_t = b(kappa) * kappa * |grad phi|,   b(kappa) = 1 if |kappa| > kappa0 else 0            (eqns 5,6)

with the local curvature (eqn 4)

    kappa = (phi_x^2 phi_yy - 2 phi_x phi_y phi_xy + phi_y^2 phi_xx) / |grad phi|^3,

and a separate gap/bridge-removal step for narrow straight features (zero curvature along their length that
curvature limiting alone misses). These are the PROJECTION steps applied to the (detached) level set between
adjoint gradient-descent steps -- the structure keeps evolving to accommodate the rule (not a one-shot
projection). All numpy/scipy: no autograd, no GPU.

Convention: phi >= 0 == solid (matches nmag.levelset / rho_of). min feature/radius in PIXELS.
"""
import numpy as np
from scipy import ndimage

__all__ = ["curvature", "curvature_limit", "remove_thin_features", "min_radius_px", "drc_project"]


def _derivs(phi):
    py, px = np.gradient(phi)                       # d/dy (axis0), d/dx (axis1)
    pyy, pyx = np.gradient(py)
    pxy, pxx = np.gradient(px)
    return px, py, pxx, pyy, 0.5 * (pxy + pyx)


def curvature(phi, eps=1e-9):
    """Local boundary curvature kappa(x,y) of the level set (eqn 4)."""
    px, py, pxx, pyy, pxy = _derivs(phi)
    g2 = px * px + py * py
    gmag = np.sqrt(g2 + eps)
    return (px * px * pyy - 2.0 * px * py * pxy + py * py * pxx) / (gmag ** 3 + eps)


def max_curvature_near_interface(phi, band=3.0):
    """Max |curvature| of the smooth phi=0 contour (in a |phi|<band cell band). The Piggott min-radius rule
    is a property of the CONTINUOUS level set, so it is certified here on phi -- NOT on the pixelated binary
    (whose sharp pixel corners always read as radius ~0.5). achieved min radius of curvature = 1/this."""
    k = curvature(phi)
    m = np.abs(phi) < band
    return float(np.abs(k[m]).max()) if m.any() else 0.0


def curvature_limit(phi, kappa0_px, dt=0.15, n_iter=80, eps=1e-9):
    """Evolve phi by phi_t = b(kappa) kappa |grad phi| until |kappa| <= kappa0 (eqns 5,6), rounding features
    below the minimum radius of curvature 1/kappa0. kappa0_px is in 1/pixels (= 1/min_radius_px). Returns the
    smoothed phi (same sign convention). Explicit; dt<=0.2 keeps the curvature flow stable."""
    phi = phi.astype(np.float64).copy()
    for _ in range(n_iter):
        px, py, pxx, pyy, pxy = _derivs(phi)
        g2 = px * px + py * py
        gmag = np.sqrt(g2 + eps)
        kap = (px * px * pyy - 2.0 * px * py * pxy + py * py * pxx) / (gmag ** 3 + eps)
        b = (np.abs(kap) > kappa0_px).astype(np.float64)
        phi = phi + dt * b * kap * gmag             # curvature flow, gated to high-curvature regions
    return phi


def _disk(radius_px):
    r = int(np.ceil(radius_px)); n = 2 * r + 1
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= (radius_px ** 2 + 1e-9)


def remove_thin_features(binary, min_px):
    """Remove solid bridges/protrusions AND void gaps/holes narrower than min_px, via morphological opening
    then closing with a disk of radius min_px/2. This is the gap/bridge supplement to curvature limiting
    (handles straight thin features). border_value keeps domain-edge leads intact."""
    solid = binary >= 0.5
    se = _disk(min_px / 2.0)
    solid = ndimage.binary_opening(solid, structure=se, border_value=1)   # cut thin solid bridges/spurs
    solid = ndimage.binary_closing(solid, structure=se, border_value=0)   # fill thin void gaps/holes
    return solid.astype(binary.dtype)


def min_radius_px(binary, dmax=40):
    """Certified minimum feature radius (px): the largest disk radius r for which a morphological OPENING of
    BOTH the solid and the void by disk(r) is the identity (Schubert Eq.1 style). = min(solid,void) feature."""
    solid = binary >= 0.5
    def largest(mask):
        r = 0.5
        while r <= dmax:
            se = _disk(r + 0.5)
            if not np.array_equal(ndimage.binary_opening(mask, structure=se, border_value=1), mask):
                return r
            r += 0.5
        return float(dmax)
    return min(largest(solid), largest(~solid))


def drc_project(phi, min_radius_px_target, dt=0.15, n_iter=120):
    """One DRC projection: curvature-limit the smooth level set to a min radius of curvature, gap/bridge-remove
    thin straight features on the resulting binary, and re-embed as a signed distance so the next adjoint step
    has a clean gradient. Returns (phi_proj, binary, achieved_min_radius_px) where the achieved radius is
    certified on the SMOOTH contour (= 1/max|kappa|). Called between gradient steps in the Piggott outer loop."""
    kappa0 = 1.0 / float(min_radius_px_target)
    # Piggott order: (c) gap/bridge removal FIRST, then (d) curvature limit. Cut thin straight features on the
    # binary, re-embed as a signed distance, then round all corners to the min radius on the smooth level set.
    binary0 = remove_thin_features((phi >= 0).astype(np.float64), 2.0 * min_radius_px_target)
    solid0 = binary0 >= 0.5
    phi1 = ndimage.distance_transform_edt(solid0) - ndimage.distance_transform_edt(~solid0)
    phi_s = curvature_limit(phi1, kappa0, dt=dt, n_iter=n_iter)
    kmax = max_curvature_near_interface(phi_s)                             # certify on the SMOOTH contour
    achieved_radius = (1.0 / kmax) if kmax > 1e-9 else float("inf")
    binary = (phi_s >= 0).astype(np.float64)
    return phi_s.astype(np.float64), binary, achieved_radius


if __name__ == "__main__":
    # self-test: a sharp-cornered block + a thin spur. curvature limiting must cap max|kappa| at ~1/R (round
    # the corners to radius R); gap/bridge removal must cut the thin spur.
    N, R = 80, 6.0                                    # target min radius 6 px
    img = np.zeros((N, N))
    img[10:70, 10:40] = 1.0                           # a block (sharp corners -> high curvature)
    img[20:24, 50:70] = 1.0                           # a thin (4px) spur -> must be cut (4 < 2R=12)
    phi = ndimage.distance_transform_edt(img >= 0.5) - ndimage.distance_transform_edt(img < 0.5)
    k0 = max_curvature_near_interface(phi)
    phi_p, binp, rp = drc_project(phi, R)
    print(f"[fabcurv self-test] max|kappa| before={k0:.3f} (radius {1/k0:.1f}px) -> after DRC radius={rp:.1f}px (target {R:.0f}px)")
    print(f"  thin 4px spur removed: {bool(binp[20:24, 55:70].sum() == 0)}")
    ok = rp >= R - 1.0
    print(f"  PASS (achieved radius >= target-1 AND spur cut): {bool(ok and binp[20:24,55:70].sum()==0)}")
    print("FABCURV_SELFTEST_DONE")
