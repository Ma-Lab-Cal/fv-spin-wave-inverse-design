"""Minimum-width certifier / projection with an EVEN (2x2) structuring element, built from explicit offsets.

scipy.ndimage.binary_opening with an even-sized structure and its default origin is NOT an opening (it translates
by half a pixel: on a legal mask it adds pixels and removes none), so the 40 nm rule on a 20 nm grid -- minimum width
2 cells in both phases, i.e. every pixel covered by a 2x2 block of its own phase -- is implemented here directly:
    erosion  E(x) = AND_{d in {0,1}^2} m(x + d)          (block anchored at x)
    opening  O(x) = OR_{d in {0,1}^2} E(x - d)           (union of the surviving blocks)  -- anti-extensive, idempotent
Outside the array the phase is taken as continuing (border = same phase), matching the campaign certifier's
border_value=1 convention.  A 2-cell strip passes, a 1-cell strip, bump or notch fails; convex corners pass.
"""
import numpy as np


def _pad(m, k, value):
    return np.pad(m, k, mode="constant", constant_values=value)


def open_sq2(m):
    p = _pad(m, 1, True)                                   # border = same phase
    E = p[:-1, :-1] & p[1:, :-1] & p[:-1, 1:] & p[1:, 1:]  # E[i,j] = block at (i,j)..(i+1,j+1) of the padded array
    Ep = _pad(E, 1, False)
    O = Ep[1:, 1:] | Ep[:-1, 1:] | Ep[1:, :-1] | Ep[:-1, :-1]
    return O[1:-1, 1:-1] if O.shape != m.shape else O


def open_sq2_full(m):
    """same as open_sq2 but returns the array aligned to m (helper kept explicit for clarity)."""
    p = _pad(m, 1, True)
    n0, n1 = p.shape
    E = p[:n0 - 1, :n1 - 1] & p[1:, :n1 - 1] & p[:n0 - 1, 1:] & p[1:, 1:]        # shape (n0-1, n1-1), block anchor
    O = np.zeros_like(p)
    O[:-1, :-1] |= E; O[1:, :-1] |= E; O[:-1, 1:] |= E; O[1:, 1:] |= E
    return O[1:-1, 1:-1]


def open_sqn_full(m, n=2):
    """Opening by an n x n square (explicit construction; n=2 reproduces open_sq2_full). Border = same phase.
    n = 2*MINR_NM/dxnm: the 40 nm rule is 2x2 on a 20 nm grid and 4x4 on a 10 nm grid."""
    n = int(n)
    if n == 2:
        return open_sq2_full(m)
    p = _pad(m, n - 1, True)
    n0, n1 = p.shape
    E = np.ones((n0 - n + 1, n1 - n + 1), dtype=bool)                   # E[i,j]: block anchored at (i,j) is all-phase
    for di in range(n):
        for dj in range(n):
            E &= p[di:di + n0 - n + 1, dj:dj + n1 - n + 1]
    O = np.zeros_like(p)
    for di in range(n):
        for dj in range(n):
            O[di:di + n0 - n + 1, dj:dj + n1 - n + 1] |= E
    return O[n - 1:-(n - 1), n - 1:-(n - 1)]


def violations(b, n=2):
    """cells of either phase not covered by an n x n block of that phase (min width n cells)."""
    return (b & ~open_sqn_full(b, n)) | (~b & ~open_sqn_full(~b, n))


def project_sqn(b, n=2, iters=20, repair=True, sym=False):
    """opening (remove thin solid) then closing (remove thin void), to a fixed point; idempotent on legal masks.
    Features that are thin in BOTH phases (e.g. a 3-cell solid stub whose removal leaves a 3-cell void notch) cycle under
    open/close and survive as a violation floor; with repair=True such cells are legalized by block filling: every
    remaining violating cell of phase P gets the n x n block of P that covers it with the fewest changed cells (solid
    first, then void), iterated until the certifier is clean (bounded)."""
    x = b.copy()
    for _ in range(iters):
        y = open_sqn_full(x, n)
        y = ~open_sqn_full(~y, n)
        if (y == x).all():
            break
        x = y
    if not repair:
        return x
    n = int(n)
    for _ in range(4 * iters):
        v = violations(x, n)
        if not v.any():
            break
        xs, ys = np.nonzero(v)
        i, j = int(xs[0]), int(ys[0]); phase = bool(x[i, j])
        best = None
        for di in range(n):
            for dj in range(n):
                a, c = i - di, j - dj
                if a < 0 or c < 0 or a + n > x.shape[0] or c + n > x.shape[1]:
                    continue
                blk = x[a:a + n, c:c + n]
                cost = int((blk != phase).sum())
                if best is None or cost < best[0]:
                    best = (cost, a, c)
        if best is None:
            break
        _, a, c = best
        x[a:a + n, c:c + n] = phase
        if sym:                                               # mirror (axis 1) image of the same fill
            x[:, ::-1][a:a + n, c:c + n] = phase
            if sym == "xy":                                   # D2 symmetry, axis-0 and both-axes images
                x[::-1, :][a:a + n, c:c + n] = phase
                x[::-1, ::-1][a:a + n, c:c + n] = phase
    return x


# ---------------------------------------------------------------------------------- minimum radius of curvature (2026-10-19)
# The n x n square rule allows sharp 90-degree corners. A minimum radius of curvature r is enforced with a DISK
# structuring element: a mask is r-regular (min feature/gap 2r AND every convex/concave boundary radius >= r) iff it is
# invariant under opening and closing by the disk. For the 40 nm rule on the 10 nm grid the disk of diameter n = 4 cells
# centred on a cell corner is the 4 x 4 square minus its corner cells (12 cells; Schubert's notched-square brush),
# i.e. min width 40 nm and min radius of curvature 20 nm.
def disk_se(n):
    """n x n boolean disk of diameter n cells centred on the block centre (n even: a cell corner)."""
    c = (n - 1) / 2.0
    yy, xx = np.mgrid[0:n, 0:n]
    return ((xx - c) ** 2 + (yy - c) ** 2) <= (n / 2.0) ** 2 + 1e-9


def open_se_full(m, se):
    """Opening by an arbitrary structuring element (explicit erosion/dilation over its offsets; border = same phase)."""
    k0, k1 = se.shape
    P = max(k0, k1) - 1
    p = _pad(m, P, True)
    n0, n1 = p.shape
    offs = list(zip(*np.nonzero(se)))
    E = np.ones((n0 - k0 + 1, n1 - k1 + 1), dtype=bool)
    for di, dj in offs:
        E &= p[di:di + n0 - k0 + 1, dj:dj + n1 - k1 + 1]
    O = np.zeros_like(p)
    for di, dj in offs:
        O[di:di + n0 - k0 + 1, dj:dj + n1 - k1 + 1] |= E
    return O[P:-P, P:-P]


def violations_se(b, se):
    return (b & ~open_se_full(b, se)) | (~b & ~open_se_full(~b, se))


def violations_drc(b, n=4, nd=None):
    """40 nm DRC on the 10 nm grid (n = 4): min width (n x n square) AND min radius of curvature nd/2 cells (disk of
    diameter nd, default n). nd = 8 also makes the min feature/gap 80 nm."""
    return violations(b, n) | violations_se(b, disk_se(nd or n))


def _repair_se(x, se, phase_cells, max_iter, sym=False):
    """block-fill repair with SE placements: each violating cell of phase P gets the placement of P covering it that changes
    the fewest cells."""
    offs = np.array(list(zip(*np.nonzero(se))))
    k0, k1 = se.shape
    for _ in range(max_iter):
        v = phase_cells(x)
        if not v.any():
            return x, True
        xs, ys = np.nonzero(v)
        i, j = int(xs[0]), int(ys[0]); phase = bool(x[i, j])
        best = None
        for di, dj in offs:                                   # anchor so that offset (di, dj) lands on (i, j)
            a, c = i - di, j - dj
            if a < 0 or c < 0 or a + k0 > x.shape[0] or c + k1 > x.shape[1]:
                continue
            cells = (offs[:, 0] + a, offs[:, 1] + c)
            cost = int((x[cells] != phase).sum())
            if best is None or cost < best[0]:
                best = (cost, a, c)
        if best is None:
            return x, False
        _, a, c = best
        x[(offs[:, 0] + a, offs[:, 1] + c)] = phase
        if sym:
            x[:, ::-1][(offs[:, 0] + a, offs[:, 1] + c)] = phase
            if sym == "xy":                                   # D2 symmetry
                x[::-1, :][(offs[:, 0] + a, offs[:, 1] + c)] = phase
                x[::-1, ::-1][(offs[:, 0] + a, offs[:, 1] + c)] = phase
    return x, not phase_cells(x).any()


def project_drc(b, n=4, iters=20, rounds=6, sym=False, nd=None):
    """Legalise to the 40 nm DRC (square min width + disk min radius): alternate disk open/close and square open/close to a
    fixed point, then block-fill repair with disk placements (whose union is round, so it does not re-create corners) and
    square placements, until violations_drc is clean (bounded). nd: disk diameter in cells (default n)."""
    se = disk_se(nd or n)
    x = b.copy()
    for _ in range(rounds):
        for _ in range(iters):
            y = open_se_full(x, se)
            y = ~open_se_full(~y, se)
            y = open_sqn_full(y, n)
            y = ~open_sqn_full(~y, n)
            if (y == x).all():
                break
            x = y
        if not violations_drc(x, n, nd).any():
            return x
        x, _ = _repair_se(x, se, lambda z: violations_se(z, se), 40 * iters, sym=sym)
        x = project_sqn(x, n, iters, repair=True, sym=sym)
        if not violations_drc(x, n, nd).any():
            return x
    return x


def repair_clusters(x, n=4, nd=None, allow=None, radii=(2, 3, 4, 6, 8, 12), rounds=8):
    """Last resort after project_drc (added for a diagonal pinch where a slit met the output-gap void
    was a fixed point of project_drc, 23 cells left). Each remaining violation cluster is resolved on its own: the cluster,
    dilated by a disk of radius r, is set to void ('merge' the regions it pinches) or to solid ('separate' them), a local crop
    is re-legalised with project_drc, and over all radii and both phases the candidate that clears the cluster changing the fewest
    cells is kept. allow: cells that may change (the legaliser band). Not for mirror-symmetric designs (the crop is one-sided).
    Returns (mask, clean)."""
    from scipy import ndimage
    nd = nd or n
    x = x.copy()
    allow = np.ones_like(x, dtype=bool) if allow is None else allow
    M = 4 * nd                                                # crop margin around the cluster
    for _ in range(rounds):
        v = violations_drc(x, n, nd)
        if not v.any():
            return x, True
        lab, k = ndimage.label(ndimage.binary_dilation(v, iterations=nd // 2))
        for c in range(1, k + 1):
            near = lab == c
            vx = violations_drc(x, n, nd)
            cl = near & vx
            if not cl.any():
                continue
            best = None
            for r in radii:
                reg = ndimage.binary_dilation(cl, structure=disk_se(2 * r + 1)) & allow
                ii, jj = np.nonzero(reg | cl)
                i0, i1 = max(ii.min() - M, 0), min(ii.max() + M + 1, x.shape[0])
                j0, j1 = max(jj.min() - M, 0), min(jj.max() + M + 1, x.shape[1])
                inner = np.zeros_like(x, dtype=bool)
                inner[max(i0 + nd, 0):i1 - nd, max(j0 + nd, 0):j1 - nd] = True
                inner &= allow
                for phase in (False, True):
                    y = x.copy()
                    y[reg] = phase
                    yc = project_drc(y[i0:i1, j0:j1], n, nd=nd)
                    z = x.copy()
                    z[i0:i1, j0:j1] = np.where(inner[i0:i1, j0:j1], yc, x[i0:i1, j0:j1])
                    vz = violations_drc(z, n, nd)
                    if (vz & (near | inner)).any() or vz.sum() >= vx.sum():
                        continue
                    cost = int((z != x).sum())
                    if best is None or cost < best[0]:
                        best = (cost, z)
            if best is not None:
                x = best[1]
    return x, not violations_drc(x, n, nd).any()


def project_sq2(b, iters=20):
    return project_sqn(b, 2, iters)


if __name__ == "__main__":
    t = np.zeros((20, 20), bool); t[5:15, 5:15] = True
    tb = t.copy(); tb[10, 15] = True; tn = t.copy(); tn[10, 14] = False
    s1 = np.zeros((20, 20), bool); s1[:, 9:10] = True; s2 = np.zeros((20, 20), bool); s2[:, 9:11] = True
    d = np.zeros((30, 30), bool)
    for i in range(30): d[i, :i] = True
    for nm, m in [("rectangle", t), ("rect+1px bump", tb), ("rect+1px notch", tn), ("1px strip", s1), ("2px strip", s2), ("45deg staircase", d)]:
        o = open_sq2_full(m)
        print(f"{nm:16s} viol={int(violations(m).sum()):3d} opening removed={int((m & ~o).sum()):3d} added={int((o & ~m).sum())} idempotent={bool((open_sq2_full(o) == o).all())}")
