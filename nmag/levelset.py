"""RBF level-set parameterization (Voronov et al., npj Spintronics 2025).

Design variables are the amplitudes ``s`` of cone radial basis functions. The
level-set field is a smooth-max over the cones; a fixed-width sigmoid maps it to a
material density in [0,1]. VALIDATED by finite-difference gradient agreement
(<0.2%).

Two hard-won rules (both gave zero/garbage gradients when violated):
  * smooth-max via stable LogSumExp, NOT a p-norm of shifted positives.
  * do NOT renormalize Phi by its own data-dependent max inside the differentiable
    path (kills s-sensitivity); renormalize the amplitudes BETWEEN steps instead
    (``renorm_amplitudes``). The sigmoid ``width`` (a fixed length ~1 cell) is the
    binarization/continuation knob, shrunk toward sub-cell for a sharp boundary.
  * cone amplitude scale must match RBF center SPACING so cones overlap to fill
    the slab.
"""
import torch

__all__ = ["make_centers", "cell_coords", "rbf_phi", "phi_to_rho", "renorm_amplitudes"]


def cell_coords(nx, ny, dx, device):
    """Cell-center coordinates (meters) as (nx,ny) tensors XC, YC."""
    xc = (torch.arange(nx, dtype=torch.float64, device=device) + 0.5) * dx[0]
    yc = (torch.arange(ny, dtype=torch.float64, device=device) + 0.5) * dx[1]
    return torch.meshgrid(xc, yc, indexing="ij")


def make_centers(rect, n_x, n_y, device):
    """Evenly spaced RBF centers over rect=(x0,x1,y0,y1) [m]. Returns (CX, CY) flat."""
    x0, x1, y0, y1 = rect
    cxs = torch.linspace(x0, x1, n_x, dtype=torch.float64, device=device)
    cys = torch.linspace(y0, y1, n_y, dtype=torch.float64, device=device)
    CX, CY = torch.meshgrid(cxs, cys, indexing="ij")
    return CX.reshape(-1), CY.reshape(-1)


def rbf_phi(s, XC, YC, CX, CY, cone_c, beta_max):
    """Level-set field Phi(x) = smooth-max_i [ s_i - sqrt(dist_i^2 + cone_c^2) ].

    s: (N,) amplitudes [m]; XC,YC: (nx,ny) coords; CX,CY: (N,) centers; cone_c [m];
    beta_max [1/m] smooth-max sharpness over RBFs. Returns Phi (nx,ny) [m].
    """
    d = torch.sqrt((XC[..., None] - CX) ** 2 + (YC[..., None] - CY) ** 2 + cone_c ** 2)
    g = s[None, None, :] - d
    gmax = g.amax(dim=-1, keepdim=True)
    return (gmax + torch.log(torch.exp(beta_max * (g - gmax)).sum(-1, keepdim=True)) / beta_max).squeeze(-1)


def phi_to_rho(phi, width, design_mask, eps):
    """Map level-set to density via fixed-width sigmoid, only inside design_mask.

    rho = 1 outside the design region (fixed solid leads/slab handled by caller via
    design_mask=0 there), = sigmoid(phi/width) inside. Clamped to [eps, 1].
    """
    psi = torch.sigmoid(phi / width)
    rho = (1.0 - design_mask) + design_mask * psi
    return rho.clamp(min=eps, max=1.0)


@torch.no_grad()
def renorm_amplitudes(s, XC, YC, CX, CY, cone_c, beta_max, target=5e-7):
    """Between-step renormalization (Voronov): rescale amplitudes so the level-set
    magnitude stays O(target) [m, a physical length ~design size], controlling
    boundary-motion speed. Done OUTSIDE the gradient path. Optional."""
    phi = rbf_phi(s, XC, YC, CX, CY, cone_c, beta_max)
    scale = phi.abs().amax().clamp_min(1e-30)
    return s * (target / scale)
