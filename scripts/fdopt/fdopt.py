"""FDFD topology re-optimisation of the four FVMSW devices on a 10 nm grid with a 40 nm minimum feature.

Forward model: the linearised-LLG frequency-domain solver nmag.freq (PlanarLLG + probed block-tridiagonal preconditioner
+ FGMRES; adjoint by FDSolve), verified against NeuralMag time-domain runs in.

Parameterisation:
  RBF level set (cones L 60 nm, rounding 15 nm, smooth-max 1/8 nm) -> sigmoid (8 nm) design field inside the design
  envelope -> cone ("hat") filter R 60 nm on the FULL grid (fixed leads and the void exterior included, so features
  formed together with the outline and the lead stubs are filtered like interior ones) -> tanh projection at 0.5
  (soft beta 4 in the continuation phase, STE-hard beta 32 in the binarisation/settle phases).
  Zhou constraints g_s/g_v (eta_e 0.55 / eta_d 0.45: a 4-cell = 40 nm strip passes, 3 cells fail) are evaluated on the
  design envelope DILATED by R into the exterior, i.e. also along the external boundary; the certifier is the 4x4
  opening (nmag.minwidth) on the full device mask (leads + design + exterior).

Instrument (calorimetric, reference-normalised; exact in the steady state the FDFD solves for, given absorbers that do
not reflect -- the pads here reflect |r|^2 <= 1e-5, scripts/fdopt/absorber_scan.py):
  WD = alpha_node * rho_node * (|M_x|^2 + |M_y|^2)    (Gilbert dissipation density, nodal)
  P_inc = sum WD beyond the input plane x_in in a straight-lead reference with the same source
  T_p = (sum WD beyond the port plane x_out in port p's y-sector) / P_inc,   R = 1 - (sum WD beyond x_in) / P_inc,
  loss = 1 - R - sum_p T_p  (Gilbert loss in the design region and the guards).
The incident wave is design-independent because the source sits in a uniform lead backed by a non-reflecting pad, so
the reference normalisation has none of the cavity bias it had in earlier, shorter simulation domains.

Mode splitter: the drives are PURE EIGENMODES of the 600 nm input lead -- two line sources (even / odd transverse
profile) are combined with the inverse of their 2x2 launch matrix, measured by a two-exponential matrix-pencil fit of
the straight-lead reference.

Usage:  python scripts/fdopt/fdopt.py <device> <outdir>      device in triway | triway3f | lpf | demux | modesplit | lpf_h | demux_h | modesplit_h
Env:    N1 N2 N3 (phase steps), LR1 LR2 LR3, GC_W, GC_START, GC_RAMP, BETA1, TOL, PREC_BUDGET_GB, USE_GRAPH, SMOKE
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import neuralmag as nm  # noqa: E402
from scipy import constants  # noqa: E402

from nmag.freq import PlanarLLG, TridiagPreconditioner, FDSolve, gmres, graphed, default_restart  # noqa: E402
from nmag.geomcon import cone_kernel, hat_filter, project, constraints  # noqa: E402
from nmag.levelset import rbf_phi  # noqa: E402
from nmag import minwidth as MW  # noqa: E402

DEV = os.environ.get("FDOPT_DEV", "cuda")         # FDOPT_DEV=cpu (+ CUDA_VISIBLE_DEVICES="") for small checks
Ms, A_EX, ALPHA = 140e3, 3.5e-12, 2e-4
HB = 0.2 / constants.mu_0                         # 200 mT z bias (run_*.py drivers use scipy's mu_0)
BIAS = (0.0, 0.0, HB)
DXNM = 10.0
DX = (DXNM * 1e-9, DXNM * 1e-9, 100e-9)
EPS = 1e-7
H0 = 0.01 * Ms                                    # drive amplitude (linear regime; FDFD is amplitude-independent)

_f = lambda n, d: float(os.environ.get(n, d))
_i = lambda n, d: int(os.environ.get(n, d))


def clamp_fwd(rho):
    """rho clamped to [EPS, 1] in the forward pass only; the gradient passes unchanged.
    rho.clamp passes no gradient where the forward value lies outside [EPS, 1]: every STE/legal void cell (forward exactly 0),
    so the void side of the edge band was blind in every run before 2026-11-02. CLAMP_LEGACY=1 = the old behaviour."""
    if _i("CLAMP_LEGACY", 0):
        return rho.clamp(min=EPS, max=1.0)
    return rho + (rho.clamp(min=EPS, max=1.0) - rho).detach()


def log(*a):
    print(*a, flush=True)


# ============================================================================================ device geometry
# All lengths in 10-nm cells. The legacy design envelopes and lead widths are kept; absorbers are
# quartic Gilbert-alpha ramps (a_max 0.5) long enough for |r|^2 <= 1e-5 at the operating point of every lead
# (absorber_scan: 400 nm @ 2.6/2.8 GHz -> 2 um; 300 nm @ 2.6 GHz (lambda 1.9 um) -> 6 um).
DEVICES = {
    "triway": dict(SX=154, SY=200, win=40, outs={"N": (50, 40), "E": (0, 40), "S": (-50, 40)}, corner=28, nrbf=30,
                   hole_n=4, padL=200, padR=200, src_gap=150, out_len=150, margin_y=20,
                   channels=[dict(name="2.8", f0=2.8e9, drive="even",
                                  targets={"N": (1 / 3, 1.0), "E": (1 / 3, 1.0), "S": (1 / 3, 1.0)})]),
    "lpf": dict(SX=140, SY=96, win=40, outs={"out": (0, 40)}, corner=24, nrbf=24, hole_n=3,
                padL=200, padR=200, src_gap=150, out_len=150, margin_y=20,
                channels=[dict(name="2.6", f0=2.6e9, drive="even", targets={"out": (1.0, 1.0)}),
                          dict(name="2.8", f0=2.8e9, drive="even", targets={"out": (0.0, 1.0)})]),
    "modesplit": dict(SX=120, SY=200, win=60, outs={"N": (50, 30), "S": (-50, 30)}, corner=28, nrbf=24, hole_n=3,
                      padL=200, padR=600, src_gap=150, out_len=150, margin_y=20,
                      channels=[dict(name="m1", f0=2.6e9, drive="m1", targets={"N": (1.0, 1.0), "S": (0.0, 0.5)}),
                                dict(name="m2", f0=2.6e9, drive="m2", targets={"S": (1.0, 1.0), "N": (0.0, 0.5)})]),
    # demux: the legacy 1 um x 1 um region in a 1.28 um wide domain, 300 nm conduits (the input lead is 300 nm on
    # the 10 nm grid; the 280 nm lead of the 20 nm runs sat 30 MHz above cutoff and no pad absorbs it, absorber_scan)
    # NRBF 24 (legacy 20): with 24 RBFs the holes recipe of the other devices (3x3 clusters of 5x5 RBFs, inset 4) gives
    # separated holes; on 20 RBFs its clusters touch (linspace(4, 15, 3) -> 4, 10, 15) and the seed degenerates.
    "demux": dict(SX=100, SY=100, win=30, outs={"TOP": (35, 30), "BOT": (-35, 30)}, corner=0, nrbf=24, hole_n=3,
                  padL=600, padR=600, src_gap=200, out_len=150, margin_y=14, flush_outs=True,
                  channels=[dict(name="f1", f0=2.6e9, drive="even", targets={"BOT": (1.0, 1.0), "TOP": (0.0, 0.5)}),
                            dict(name="f2", f0=2.8e9, drive="even", targets={"TOP": (1.0, 1.0), "BOT": (0.0, 0.5)})]),
    # triway3f (2026-10-17): the 1:3 splitter with HALF the design area (124 x 124 cells, corner 20: 1.50 um^2 vs 3.01 um^2)
    # and the three outputs on three different faces (input W; outputs N, E, S centred on their faces), so the output
    # leads diverge at once instead of running side by side as the coupled E-face leads of "triway" do.
    # N/S leads run along y into quartic y pads of padT cells (same 2 um as the x pads). out_len 150 (pads 1.5 um from
    # the design region, as in "triway"): with out_len 50 (run4rnd) the optimiser parked a strong cut-off odd-mode near
    # field (kappa ~1.8e6 /m) in the S lead that the pad 0.5 um away absorbed and the readout counted as T_S; with the pads
    # moved out the split drifted 0.31/0.32/0.31 -> 0.36/0.32/0.26 (scripts/fdopt/check_leads3f.py, lead_modes3f.py).
    # Mesh 834x824 -> forward-solve peak 73.4 GB on an A100-80GB (PREC_BUDGET_GB 20, RESTART 300).
    "triway3f": dict(SX=124, SY=124, win=40, faces={"N": 40, "E": 40, "S": 40}, corner=20, nrbf=22, hole_n=3,
                     padL=200, padR=200, padT=200, src_gap=150, out_len=150, margin_y=0,
                     channels=[dict(name="2.8", f0=2.8e9, drive="even",
                                    targets={"N": (1 / 3, 1.0), "E": (1 / 3, 1.0), "S": (1 / 3, 1.0)})]),
    # triway3f350: triway3f with all four leads
    # 350 nm (odd mode 1/kappa 0.16 um vs 0.56 um at 400 nm, scripts/fdopt/lead_width_scan.py), port planes 1 um out (odd near
    # field < 1e-5 of |m|^2 there), and three channels f0 - 2 / f0 / f0 + 2 MHz averaged (run7cross's N/E balance moved ~0.035
    # per MHz; the 4 um-lead static stray field alone is -0.9 MHz, scripts/fdopt/long_leads.py). Run with PREC_SHARE_REL=1e-3
    # (one preconditioner for the three channels).
    "triway3f350": dict(SX=124, SY=124, win=35, faces={"N": 35, "E": 35, "S": 35}, corner=20, nrbf=22, hole_n=3,
                        padL=200, padR=200, padT=200, src_gap=150, out_len=150, margin_y=0, outmon=100,
                        channels=[dict(name=f"{f:.3f}", f0=f * 1e9, drive="even",
                                       targets={"N": (1 / 3, 1 / 3), "E": (1 / 3, 1 / 3), "S": (1 / 3, 1 / 3)})
                                  for f in (2.798, 2.800, 2.802)]),
    # triway3f350sym:
    # triway3f350 with SY 125 so that the 35-cell leads and the design region share one mirror axis (a 35-cell lead is centred
    # on a cell, a 124-cell region between two). Design.sym ties RBF row j to row nrbf-1-j (s -> (s + mirror s) / 2).
    "triway3f350sym": dict(SX=124, SY=125, win=35, faces={"N": 35, "E": 35, "S": 35}, corner=20, nrbf=22, hole_n=3,
                           padL=200, padR=200, padT=200, src_gap=150, out_len=150, margin_y=0, outmon=100, mirror_y=True,
                           channels=[dict(name=f"{f:.3f}", f0=f * 1e9, drive="even",
                                          targets={"N": (1 / 3, 1 / 3), "E": (1 / 3, 1 / 3), "S": (1 / 3, 1 / 3)})
                                     for f in (2.798, 2.800, 2.802)]),
    # Half-area variants of the other three: ONLY the design region changes; leads,
    # output positions, ports, absorbers, drives and out_len 150 are those of the verified campaigns, so the
    # readout carries over and the output leads do not move closer. lpf: shape-similar (x 1/sqrt2). demux / modesplit: half
    # the length at the full height (shape-similar would put the flush demux leads 110 nm apart and the mode-splitter
    # outputs inside the corner arcs). Random seed RNG 1 (hole sizes are physical): hole_n 2 for lpf_h / demux_h (2 / 3 holes;
    # hole_n 3 does not fit the 500 nm demux), hole_n 3 for modesplit_h (6 holes; hole_n 2 placed only 2).
    # lpf_h corner 10: the arc must end before the lead (14-cell margin; the full lpf keeps 4 cells of straight edge too).
    # corner 17 (x 1/sqrt2) cut a fixed notch at the lead: 12 sub-40 nm cells no design can remove (run6rnd_corner17).
    "lpf_h": dict(SX=99, SY=68, win=40, outs={"out": (0, 40)}, corner=10, nrbf=20, hole_n=2,
                  padL=200, padR=200, src_gap=150, out_len=150, margin_y=20,
                  channels=[dict(name="2.6", f0=2.6e9, drive="even", targets={"out": (1.0, 1.0)}),
                            dict(name="2.8", f0=2.8e9, drive="even", targets={"out": (0.0, 1.0)})]),
    # modesplit_h350: on the 10 nm
    # grid at 2.6 GHz the 600 nm input is THREE-mode (n = 3 guided from ~595 nm; the first odd mode from ~455 nm,
    # scripts/fdopt/twomode_scan.py). 520 nm sits mid-window: m1 lambda 453 nm, m2 lambda 917 nm (v_g 0.29 um/ns), n = 3
    # evanescent 1/kappa 0.27 um, launch purity 1 - 7e-7. Outputs 350 nm (single-mode, lambda 910 nm, odd 1/kappa 0.13 um,
    # 6 um pads |r| 1.6e-4). Input pad 3 um: m2 reflects |r| 5e-3 from the 2 um quartic pad, 5.4e-4 from 3 um.
    # lpf_h350sym: the filter with mirror symmetry about the input centreline, from a straight waveguide seed
    # (SEED_MODE=straight, see below), at minimal simulation cost and unchanged accuracy: lpf_h with
    # 350 nm leads, SY 69 so the 35-cell leads and the region share one mirror axis (corner 10 <= the 17-cell lead margins),
    # void y margins 14 cells as in the TD-validated demux (lpf_h: 20; ny 97 vs 108 -> Thomas cost ~ny^3 -28 %), port plane 1 um
    # out (outmon 100). padR 300: 2.6 GHz passes to the output and a 350 nm lead at 2.6 GHz is harder to absorb; quartic pad
    # |r| 2.0e-3 (2 um) / 7.3e-4 (2.5) / 3.8e-4 (3) / 3.7e-4 (4) (lead_width_scan.py, runs/fdopt/check/lpf350) -> 3 um is the knee.
    # padL 200: it absorbs the 2.8 GHz reflection (|r| 2.3e-4); the backward source wave cancels in the reference normalisation.
    # Seed: SEED_MODE=straight VTAPER_INSET_NM=15 (exactly the 350 nm lead continued through the region, mirror-exact, 0 DRC).
    "lpf_h350sym": dict(SX=99, SY=69, win=35, outs={"out": (0, 35)}, corner=10, nrbf=20, hole_n=2,
                        padL=200, padR=300, src_gap=150, out_len=150, margin_y=14, outmon=100, mirror_y=True,
                        channels=[dict(name="2.6", f0=2.6e9, drive="even", targets={"out": (1.0, 1.0)}),
                                  dict(name="2.8", f0=2.8e9, drive="even", targets={"out": (0.0, 1.0)})]),
    "modesplit_h350": dict(SX=60, SY=200, win=52, outs={"N": (50, 35), "S": (-50, 35)}, corner=20, nrbf=24, hole_n=3,
                           padL=300, padR=600, src_gap=150, out_len=150, margin_y=20,
                           channels=[dict(name="m1", f0=2.6e9, drive="m1", targets={"N": (1.0, 1.0), "S": (0.0, 0.5)}),
                                     dict(name="m2", f0=2.6e9, drive="m2", targets={"S": (1.0, 1.0), "N": (0.0, 0.5)})]),
    "modesplit_h": dict(SX=60, SY=200, win=60, outs={"N": (50, 30), "S": (-50, 30)}, corner=20, nrbf=24, hole_n=3,
                        padL=200, padR=600, src_gap=150, out_len=150, margin_y=20,
                        channels=[dict(name="m1", f0=2.6e9, drive="m1", targets={"N": (1.0, 1.0), "S": (0.0, 0.5)}),
                                  dict(name="m2", f0=2.6e9, drive="m2", targets={"S": (1.0, 1.0), "N": (0.0, 0.5)})]),
    "demux_h": dict(SX=50, SY=100, win=30, outs={"TOP": (35, 30), "BOT": (-35, 30)}, corner=0, nrbf=20, hole_n=2,
                    padL=600, padR=600, src_gap=200, out_len=150, margin_y=14, flush_outs=True,
                    channels=[dict(name="f1", f0=2.6e9, drive="even", targets={"BOT": (1.0, 1.0), "TOP": (0.0, 0.5)}),
                              dict(name="f2", f0=2.8e9, drive="even", targets={"TOP": (1.0, 1.0), "BOT": (0.0, 0.5)})]),
    # demux_h350: demux_h with all three leads 350 nm
    # (single-mode at 2.6 and 2.8 GHz: odd 1/kappa 0.13 / 0.16 um; 2.6 GHz 6 um pads |r| 1.6e-4). SY 110 keeps the verified
    # 400 nm gap between the flush output leads (35-cell leads in SY 100 would leave 300 nm and couple more). Port planes 1 um
    # out (outmon 100) as for triway3f350.
    "demux_h350": dict(SX=50, SY=110, win=35, outs={"TOP": (35, 35), "BOT": (-35, 35)}, corner=0, nrbf=20, hole_n=2,
                       padL=600, padR=600, src_gap=200, out_len=150, margin_y=14, flush_outs=True, outmon=100,
                       channels=[dict(name="f1", f0=2.6e9, drive="even", targets={"BOT": (1.0, 1.0), "TOP": (0.0, 0.5)}),
                                 dict(name="f2", f0=2.8e9, drive="even", targets={"TOP": (1.0, 1.0), "BOT": (0.0, 0.5)})]),
}
SRC_OFF = 10           # source line 10 cells beyond the input pad
IN_GUARD = 20          # input plane 200 nm before the design region
OUTMON = 50            # port planes 500 nm after the design region
PAD_Y = 8              # 80 nm y absorbers (the y margins are void; they only damp the ghost precession of void nodes)


class Geometry:
    def __init__(self, name):
        c = DEVICES[name]
        self.name, self.c = name, c
        SX, SY = c["SX"], c["SY"]
        faces = c.get("faces")                            # outputs on the N / E / S faces (triway3f)
        my = c["out_len"] + c["padT"] if faces else c["margin_y"]
        self.ny = SY + 2 * my
        self.s0 = c["padL"] + SRC_OFF
        self.dlo_x = self.s0 + c["src_gap"]
        self.dhi_x = self.dlo_x + SX
        self.nx = self.dhi_x + c["out_len"] + c["padR"]
        self.dlo_y, self.dhi_y = my, my + SY
        self.cyc = (self.dlo_y + self.dhi_y) // 2
        self.cxc = (self.dlo_x + self.dhi_x) // 2
        w = c["win"]
        self.in_y = (self.cyc - w // 2, self.cyc - w // 2 + w)
        self.out_y, self.out_x = {}, {}                   # E-face leads: y range; N/S-face leads: x range
        for p, wo in (faces or {}).items():
            if p == "E":
                self.out_y[p] = (self.cyc - wo // 2, self.cyc - wo // 2 + wo)
            else:
                self.out_x[p] = (self.cxc - wo // 2, self.cxc - wo // 2 + wo)
        for p, (off, wo) in ({} if faces else c["outs"]).items():
            if c.get("flush_outs"):                       # demux: outputs flush with the design-region edges
                lo = self.dhi_y - wo if off > 0 else self.dlo_y
            else:
                lo = self.cyc + off - wo // 2
            self.out_y[p] = (lo, lo + wo)
        self.x_in = self.dlo_x - IN_GUARD
        self.outmon = c.get("outmon", OUTMON)            # port-plane distance from the design region (cells)
        self.x_out = self.dhi_x + self.outmon
        # y-sectors (node indices) split midway between neighbouring output leads
        ports = sorted(self.out_y, key=lambda p: self.out_y[p][0])
        bounds = [0]
        for a, b in zip(ports[:-1], ports[1:]):
            bounds.append((self.out_y[a][1] + self.out_y[b][0]) // 2)
        bounds.append(self.ny + 1)
        self.sectors = {p: slice(bounds[i], bounds[i + 1]) for i, p in enumerate(ports)}
        # port regions on the nodal grid: E-face ports = y-sector beyond the port plane x_out; with faces, N/S = the
        # bands beyond y planes 500 nm above/below the design region, E = beyond x_out between those planes
        self.port_reg = {p: (slice(self.x_out, None), sl) for p, sl in self.sectors.items()}
        if faces:
            self.y_outN, self.y_outS = self.dhi_y + self.outmon, self.dlo_y - self.outmon
            reg = {"N": (slice(None), slice(self.y_outN, None)), "S": (slice(None), slice(0, self.y_outS + 1)),
                   "E": (slice(self.x_out, None), slice(self.y_outS + 1, self.y_outN))}
            self.port_reg = {p: reg[p] for p in faces}
        nx, ny = self.nx, self.ny
        fs = torch.zeros((nx, ny), dtype=torch.float64, device=DEV)
        fs[0:self.dlo_x, self.in_y[0]:self.in_y[1]] = 1.0
        for p, (lo, hi) in self.out_y.items():
            fs[self.dhi_x:nx, lo:hi] = 1.0
        for p, (lo, hi) in self.out_x.items():
            if p == "N":
                fs[lo:hi, self.dhi_y:ny] = 1.0
            else:
                fs[lo:hi, 0:self.dlo_y] = 1.0
        dm = torch.zeros_like(fs)
        Rc = c["corner"]
        if Rc > 0:
            sx, sy = SX, SY
            xs = torch.arange(sx, dtype=torch.float64, device=DEV)[:, None]
            ys = torch.arange(sy, dtype=torch.float64, device=DEV)[None, :]
            dxc = torch.clamp(Rc - xs, min=0) + torch.clamp(xs - (sx - 1 - Rc), min=0)
            dyc = torch.clamp(Rc - ys, min=0) + torch.clamp(ys - (sy - 1 - Rc), min=0)
            dm[self.dlo_x:self.dhi_x, self.dlo_y:self.dhi_y] = ((dxc ** 2 + dyc ** 2) <= Rc ** 2).to(torch.float64)
        else:
            dm[self.dlo_x:self.dhi_x, self.dlo_y:self.dhi_y] = 1.0
        self.fixed_solid = fs
        self.design_mask = dm * (1.0 - fs)
        # nodal Gilbert alpha: quartic pads, separate left/right lengths, thin y pads
        a = torch.full((nx + 1, ny + 1), ALPHA, dtype=torch.float64, device=DEV)
        for L, side in ((c["padL"], "L"), (c["padR"], "R")):
            r = torch.linspace(0, 1, L, dtype=torch.float64, device=DEV)
            if side == "L":
                a[:L] = torch.maximum(a[:L], (0.5 * (1 - r) ** 4)[:, None])
            else:
                a[-L:] = torch.maximum(a[-L:], (0.5 * r ** 4)[:, None])
        if faces:                                          # full quartic y pads for the N/S leads
            L = c["padT"]
            r = torch.linspace(0, 1, L, dtype=torch.float64, device=DEV)
            a[:, :L] = torch.maximum(a[:, :L], (0.5 * (1 - r) ** 4)[None, :])
            a[:, -L:] = torch.maximum(a[:, -L:], (0.5 * r ** 4)[None, :])
        else:
            r = torch.linspace(0, 1, PAD_Y, dtype=torch.float64, device=DEV)
            a[:, :PAD_Y] = torch.maximum(a[:, :PAD_Y], (0.5 * (1 - r) ** 2)[None, :])
            a[:, -PAD_Y:] = torch.maximum(a[:, -PAD_Y:], (0.5 * r ** 2)[None, :])
        self.alpha = a                                     # (nx+1, ny+1)
        # straight reference: the input lead through the whole domain
        rr = torch.full((nx, ny), EPS, dtype=torch.float64, device=DEV)
        rr[:, self.in_y[0]:self.in_y[1]] = 1.0
        self.rho_ref = rr

    def summary(self):
        return {"name": self.name, "nx": self.nx, "ny": self.ny, "dxnm": DXNM, "s0": self.s0, "dlo_x": self.dlo_x,
                "dhi_x": self.dhi_x, "dlo_y": self.dlo_y, "dhi_y": self.dhi_y, "in_y": self.in_y, "out_y": self.out_y,
                "x_in": self.x_in, "x_out": self.x_out, "sectors": {p: [s.start, s.stop] for p, s in self.sectors.items()},
                "out_x": self.out_x, "port_reg": {p: [[r[0].start, r[0].stop], [r[1].start, r[1].stop]] for p, r in self.port_reg.items()},
                "padT": self.c.get("padT"),
                "padL": self.c["padL"], "padR": self.c["padR"], "corner_cells": self.c["corner"],
                "channels": [{k: v for k, v in ch.items()} for ch in self.c["channels"]],
                "Ms": Ms, "A": A_EX, "alpha": ALPHA, "bias_T": 0.2, "h0": H0}


def make_state(rho):
    nx, ny = rho.shape
    st = nm.State(nm.Mesh([nx, ny], DX))
    st.material.Ms = Ms; st.material.A = A_EX; st.material.alpha = ALPHA
    st.rho = nm.CellFunction(st, tensor=rho)
    st.m = nm.VectorFunction(st).fill((0.0, 0.0, 1.0))
    nm.ExchangeField().register(st, "exchange"); nm.DemagField().register(st, "demag")
    nm.ExternalField(st.tensor(list(BIAS))).register(st, "bias")
    nm.TotalField("exchange", "demag", "bias").register(st)
    nm.LLGSolver(st).relax()
    return st


def node_rho(rho):
    rp = torch.nn.functional.pad(rho[None, None], (1, 1, 1, 1))[0, 0]
    return (rp[:-1, :-1] + rp[1:, :-1] + rp[:-1, 1:] + rp[1:, 1:]) / 4.0


# ============================================================================================ sources
def line_masks(G, n_mode):
    """Co-rotating circular line source at x = s0 across the input lead, transverse profile sin(n pi u), u in (0,1).
    Phasor H = mask_cos - i mask_sin; h(t) = mask_cos cos wt + mask_sin sin wt rotates x -> y like the precession."""
    lo, hi = G.in_y
    j = torch.arange(lo, hi + 1, dtype=torch.float64, device=DEV)
    u = (j - lo + 1) / (hi - lo + 2)
    prof = torch.sin(n_mode * math.pi * u)
    mc = torch.zeros((G.nx + 1, G.ny + 1, 3), dtype=torch.float64, device=DEV); ms = torch.zeros_like(mc)
    mc[G.s0, lo:hi + 1, 0] = H0 * prof
    ms[G.s0, lo:hi + 1, 1] = H0 * prof
    return mc, ms


def combine_masks(pairs):
    """sum_k c_k H_k for complex c_k, H = mask_cos - i mask_sin  ->  (mask_cos', mask_sin')."""
    mc = 0; ms = 0
    for c, (a, b) in pairs:
        c = complex(c)
        mc = mc + c.real * a + c.imag * b
        ms = ms + c.real * b - c.imag * a
    return mc, ms


def pencil(C, n_exp=2):
    """C: (n_x, n_snap) complex samples. Shared-pole matrix-pencil fit c_n = sum_j A_j z_j^n over all snapshots
    (Hankel blocks of every snapshot side by side; the signal subspace in lag space gives the poles)."""
    n = C.shape[0]
    Lp = n // 3
    H = np.stack([C[i:i + n - Lp] for i in range(Lp + 1)], 0).reshape(Lp + 1, -1)     # (lag, shift x snapshot)
    U, S, Vh = np.linalg.svd(H, full_matrices=False)
    Us = U[:, :n_exp]
    z = np.linalg.eigvals(np.linalg.pinv(Us[:-1]) @ Us[1:])
    V = np.stack([z[j] ** np.arange(n) for j in range(n_exp)], 1)
    amps = np.linalg.lstsq(V, C, rcond=None)[0]
    resid = float(np.linalg.norm(C - V @ amps) / np.linalg.norm(C))
    return z, amps, resid


# ============================================================================================ solver wrapper
class Solver:
    """Per-design FDFD solves for a set of frequencies sharing one probe (Bhat scales as 1/omega)."""

    def __init__(self, G, state):
        self.G = G
        self.state = state
        self.alpha = G.alpha[..., None]
        self.freqs = sorted({ch["f0"] for ch in G.c["channels"]})
        self.ops = {}
        F = None
        for f in self.freqs:
            self.ops[f] = PlanarLLG(state, self.alpha, BIAS, 2 * math.pi * f, rho=G.rho_ref, field=F)
            F = self.ops[f].F
        self.budget = _f("PREC_BUDGET_GB", 6.0)
        self.use_graph = _i("USE_GRAPH", 1)
        self.tol = _f("TOL", 1e-8)
        self.x0 = {}
        self.P = None

    def setup(self, rho_d):
        """rho_d: detached density. Re-probe and re-factor the preconditioners."""
        self.release()
        t0 = time.time()
        for f in self.freqs:
            self.ops[f].set_rho(rho_d)
        f_ref = self.freqs[0]
        blocks = self.ops[f_ref].probe_tridiag()
        self.P, self.G_ = {}, {}
        share = _f("PREC_SHARE_REL", 0.0)      # frequencies within this relative distance reuse one factorisation
        for f in self.freqs:                   # (robustness channels f0 +- a few MHz: one ~45 GB preconditioner, not three)
            near = [g for g in self.P if abs(f / g - 1.0) <= share]
            if near:
                self.P[f] = self.P[near[0]]
                continue
            sc = f_ref / f
            bl = blocks if sc == 1.0 else tuple(b * sc for b in blocks)
            self.P[f] = TridiagPreconditioner(self.ops[f], blocks=bl, adjoint=True, mem_budget_gb=self.budget)
            del bl
        del blocks
        if DEV == "cuda":
            torch.cuda.synchronize()
        self.t_setup = time.time() - t0
        self.facade = {}
        for f in self.freqs:
            op, P = self.ops[f], self.P[f]
            if self.use_graph:
                Gr = graphed(op, P)

                class _Op:
                    pass
                o2 = _Op(); o2.matvec = Gr["matvec"]; o2.rmatvec = Gr["rmatvec"]; o2.n = op.n
                o2.residual_param = op.residual_param
                self.facade[f] = (o2, Gr["P"], Gr)
            else:
                self.facade[f] = (op, P, None)

    def release(self):
        self.facade = {}
        self.P = None
        gc.collect(); torch.cuda.empty_cache()

    def solve(self, rho, f, mc, ms, key, tol=None, stats=None):
        """Differentiable solve; returns the tangent phasor x (2, nx+1, ny+1) complex."""
        o2, P, _ = self.facade[f]
        b = self.ops[f].drive_rhs(mc, ms)
        opts = {"tol": tol or self.tol, "stats": stats if stats is not None else {},
                "restart": _i("RESTART", 0) or default_restart(self.ops[f].n, budget_gb=self.budget * 0.5),
                "maxiter": _i("MAXITER", 4000), "release": True}
        if key in self.x0 and self.x0[key].shape == b.shape:
            opts["x0"] = self.x0[key]
        x = FDSolve.apply(rho, o2, b, P, opts)
        self.x0[key] = x.detach()
        return x


def readout(G, x, rho, P_inc):
    """Calorimetric readout of one solve: dict of torch scalars (differentiable)."""
    WD = G.alpha * node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
    D_in = WD[G.x_in:].sum()
    T = {p: WD[r].sum() / P_inc for p, r in G.port_reg.items()}
    R = 1.0 - D_in / P_inc
    loss = D_in / P_inc - sum(T.values())
    return {"T": T, "R": R, "loss": loss}


# ============================================================================================ design parameterisation
class Design:
    def __init__(self, G):
        self.G = G
        c = G.c
        self.nrbf = c["nrbf"]
        self.nrbf_y = c.get("nrbf_y", self.nrbf)     # 2026-10-30: optional separate count across (isotropic pitch in long regions)
        bx = (slice(G.dlo_x, G.dhi_x), slice(G.dlo_y, G.dhi_y))
        self.box = bx
        xc = (torch.arange(G.dlo_x, G.dhi_x, dtype=torch.float64, device=DEV) + 0.5) * DX[0]
        yc = (torch.arange(G.dlo_y, G.dhi_y, dtype=torch.float64, device=DEV) + 0.5) * DX[1]
        self.XC, self.YC = torch.meshgrid(xc, yc, indexing="ij")
        # FILTER_MARGIN (opt-in; 0 = unchanged): the level set is also evaluated on a margin of m cells
        # around the design region and fed to the cone filter there. Without it the filter sees forced void outside the region,
        # so a solid convex corner ON the region boundary (a plain section spanning the region) cannot be drawn at the 40 nm
        # radius the legaliser allows (an earlier run: 80 cells short at the section ends, J .035 -> .172). The margin cells are never
        # part of the device: density(), the legaliser and the physics use the design region only.
        self.fmargin = _i("FILTER_MARGIN", 0)
        if self.fmargin > 0:
            m = self.fmargin
            self.ebox = (max(0, G.dlo_x - m), min(G.nx, G.dhi_x + m), max(0, G.dlo_y - m), min(G.ny, G.dhi_y + m))
            x0e, x1e, y0e, y1e = self.ebox
            xe = (torch.arange(x0e, x1e, dtype=torch.float64, device=DEV) + 0.5) * DX[0]
            ye = (torch.arange(y0e, y1e, dtype=torch.float64, device=DEV) + 0.5) * DX[1]
            self.XCe, self.YCe = torch.meshgrid(xe, ye, indexing="ij")
            em = torch.zeros((G.nx, G.ny), dtype=torch.float64, device=DEV)
            em[x0e:x1e, y0e:y1e] = 1.0
            self.emask = em * (1.0 - G.fixed_solid)
            assert torch.equal(self.emask * G.design_mask, G.design_mask), "FILTER_MARGIN: design region outside the box"
        cx = torch.linspace(float(xc[0]), float(xc[-1]), self.nrbf, dtype=torch.float64, device=DEV)
        cy = torch.linspace(float(yc[0]), float(yc[-1]), self.nrbf_y, dtype=torch.float64, device=DEV)
        CX, CY = torch.meshgrid(cx, cy, indexing="ij")
        self.CX, self.CY = CX.reshape(-1), CY.reshape(-1)
        self.L, self.cone_c, self.beta_max, self.width = 60e-9, 15e-9, 1.0 / 8e-9, 8e-9
        self.R = _f("GC_R_NM", 60.0) / DXNM
        self.eta_e = _f("GC_ETA_E", 0.55); self.eta_d = 1.0 - self.eta_e
        self.c_ind = self.R ** 4
        self.beta_c = 32.0
        self.K, self.pad = cone_kernel(self.R, DEV)
        # constraint region: the design envelope dilated by R (external boundary included)
        k = int(math.ceil(self.R))
        dm = G.design_mask[None, None]
        self.cmask = (torch.nn.functional.max_pool2d(dm, 2 * k + 1, stride=1, padding=k)[0, 0] > 0).to(torch.float64)
        self.mw_n = int(round(40.0 / DXNM))
        # DRC: 40 nm min width (square) AND min radius of curvature 20 nm (disk), certified on the FULL
        # device mask; the legaliser may also change a DRC_BAND-cell band around the design region (region border, lead
        # junctions: fillets in the exterior corners, rounded lead ends), not only design cells. DRC_CURV=0: old square rule.
        self.sym = bool(c.get("mirror_y", False))
        if self.sym:                                    # the whole device must mirror onto itself about the mesh centre
            for nm_, t in (("fixed_solid", G.fixed_solid), ("design_mask", G.design_mask)):
                assert torch.equal(t, t.flip(1)), f"mirror_y: {nm_} is not symmetric about the input centreline"
            assert torch.allclose(G.alpha, G.alpha.flip(1), rtol=0, atol=1e-12), "mirror_y: alpha (pads) not symmetric"
            cy2 = self.CY.reshape(self.nrbf, self.nrbf_y)
            assert torch.allclose(cy2 + cy2.flip(1), torch.full_like(cy2, float(cy2.max() + cy2.min())), atol=1e-15), "RBF grid"
        # optional second mirror x -> -x (D2 symmetry; requires mirror_y). With a bias
        # along x the operator maps onto itself under x -> -x as well; RBF column i tied to nrbf-1-i, D2 DRC fills.
        self.symx = bool(c.get("mirror_x", False))
        if self.symx:
            assert self.sym, "mirror_x requires mirror_y (D2)"
            for nm_, t in (("fixed_solid", G.fixed_solid), ("design_mask", G.design_mask)):
                assert torch.equal(t, t.flip(0)), f"mirror_x: {nm_} is not symmetric about the region's x centre"
            assert torch.allclose(G.alpha, G.alpha.flip(0), rtol=0, atol=1e-12), "mirror_x: alpha (pads) not symmetric"
            cx2 = self.CX.reshape(self.nrbf, self.nrbf_y)
            assert torch.allclose(cx2 + cx2.flip(0), torch.full_like(cx2, float(cx2.max() + cx2.min())), atol=1e-15), "RBF grid x"
        self.drc_curv = _i("DRC_CURV", 1)
        # min radius of curvature (disk diameter disk_n cells): default 20 nm; the reported designs use DRC_R_NM=40 everywhere,
        # lead junctions included -> min feature/gap 80 nm as well
        self.disk_n = int(round(2 * _f("DRC_R_NM", 20.0) / DXNM))
        kb = _i("DRC_BAND", 2 * max(self.mw_n, self.disk_n))
        self.band = (torch.nn.functional.max_pool2d(dm, 2 * kb + 1, stride=1, padding=kb)[0, 0] > 0).cpu().numpy()

    def seed(self):
        s = self._seed()
        if self.sym and not torch.equal(s, self.symm(s)):
            # mirror-symmetric seed: keep one half (SEED_SYM_HALF upper = the N side, default) and mirror it onto the other
            s2 = s.reshape(self.nrbf, self.nrbf_y).clone()
            h = self.nrbf_y // 2
            if os.environ.get("SEED_SYM_HALF", "upper") == "upper":
                s2[:, :h] = s2[:, self.nrbf_y - h:].flip(1)
            else:
                s2[:, self.nrbf_y - h:] = s2[:, :h].flip(1)
            s = s2.reshape(-1)
            log(f"[fdopt:{self.G.name}] seed mirrored about the input centreline ({os.environ.get('SEED_SYM_HALF', 'upper')} half kept)")
        return s

    def _seed(self):
        """SEED_MODE=holes (default): legacy regular holes seed (scripts/run_legacy_all.sh SEED_FV): solid amplitude 1,
        HOLE_N x HOLE_N clusters of (2 hw + 1)^2 RBFs at amplitude -2, hw 2, inset 4 RBFs from the envelope edge.
        SEED_MODE=random: randomized holes (seed_random). SEED_MODE=cross: plain + junction (seed_cross)."""
        if os.environ.get("SEED_MODE", "holes") == "random":
            return self.seed_random()
        if os.environ.get("SEED_MODE") == "cross":
            return self.seed_cross()
        if os.environ.get("SEED_MODE") == "file":
            return self.seed_file()
        if os.environ.get("SEED_MODE") == "sfile":
            # the cone amplitudes themselves (SEED_S, .npy, e.g. saved by a seed scan after its
            # SEED_MODE=file fit), so the run starts from exactly the realised mask the scan evaluated (re-fitting that mask
            # is not exact: 8 cells off for rv110)
            G = self.G
            s = torch.tensor(np.load(os.environ["SEED_S"]), dtype=torch.float64, device=DEV).reshape(-1)
            b = self.binary(s, legal=True)
            self.seed_info = {"mode": "sfile", "file": os.environ["SEED_S"], "n_solid_rbf": int((s > 0).sum()),
                              "solid_cells_region": int(b[G.dlo_x:G.dhi_x, G.dlo_y:G.dhi_y].sum()), "viol": self.viol(b)}
            log(f"[fdopt:{G.name}] amplitude seed {os.environ['SEED_S']}: {s.numel()} amplitudes, legal mask "
                f"{self.seed_info['solid_cells_region']} solid region cells, viol {self.viol(b)}")
            return s
        if os.environ.get("SEED_MODE") == "solid":                 # 2026-10-19: solid block, no holes
            self.seed_info = {"mode": "solid"}
            log(f"[fdopt:{self.G.name}] solid seed: all {self.nrbf * self.nrbf_y} RBFs solid (design region filled, no holes)")
            return torch.ones(self.nrbf * self.nrbf_y, dtype=torch.float64, device=DEV)
        if os.environ.get("SEED_MODE") in ("vtaper", "straight", "smoothcross"):  # straight: one centred output -> the V is a
            return self.seed_vtaper()                                                # straight guide; smoothcross: + N->S guide
        n, hn, hw, m = self.nrbf, self.G.c["hole_n"], 2, 4
        s2 = torch.full((n, n), 1.0, dtype=torch.float64, device=DEV)
        idx = torch.linspace(m, n - 1 - m, hn).round().long().tolist()
        for i in idx:
            for j in idx:
                s2[max(0, i - hw):i + hw + 1, max(0, j - hw):j + hw + 1] = -2.0
        return s2.reshape(-1)

    def seed_random(self):
        """Randomized holes: the solid level set (RBF amplitude 1) with holes (amplitude -2) random in
        number (0.75-1.25 x the regular seed's count), position, size and shape.
          positions: random sequential placement inside the envelope with a minimum centre spacing (relaxed if crowded);
          size: equivalent radius uniform in [HOLE_RMIN_NM, HOLE_RMAX_NM], capped by the room to the neighbours (HOLE_GAP_NM of
                solid between holes) and to the outline (HOLE_EDGE_NM of solid);
          shape: ellipse of aspect 1..HOLE_ASPECT at a random angle, radius modulated by (1 + eps cos(n(phi - phi0))), n in {2, 3},
                eps <= 0.25.
        RBF centres within r(phi) + HOLE_REACH_NM of a hole centre get -2: the positive cones of the solid reach ~60 nm into a
        hole, so the expansion makes the OPEN hole of the blueprint approximately the drawn shape. SEED_RNG makes it reproducible."""
        import random as _r
        G = self.G
        rng = _r.Random(_i("SEED_RNG", 1))
        dx = DX[0]
        W, H = (G.dhi_x - G.dlo_x) * dx, (G.dhi_y - G.dlo_y) * dx
        x0, y0 = G.dlo_x * dx, G.dlo_y * dx
        Rc = G.c["corner"] * dx
        edge, gap = _f("HOLE_EDGE_NM", 80) * 1e-9, _f("HOLE_GAP_NM", 80) * 1e-9
        rmin, rmax, amax = _f("HOLE_RMIN_NM", 70) * 1e-9, _f("HOLE_RMAX_NM", 160) * 1e-9, _f("HOLE_ASPECT", 2.2)
        reach = _f("HOLE_REACH_NM", 55) * 1e-9
        n0 = G.c["hole_n"] ** 2
        N = rng.randint(int(round(0.75 * n0)), int(round(1.25 * n0)))

        def edge_dist(px, py):                # distance from a point to the rounded-rectangle outline (inside > 0)
            u, v = px - x0, py - y0
            d = min(u, W - u, v, H - v)
            if Rc > 0:
                cx = min(max(u, Rc), W - Rc); cy = min(max(v, Rc), H - Rc)
                if (cx != u) and (cy != v):
                    d = min(d, Rc - math.hypot(u - cx, v - cy))
            return d

        dmin = 0.8 * math.sqrt(W * H / N)
        pts = []
        tries = 0
        while len(pts) < N and tries < 40000:
            tries += 1
            if tries % 4000 == 0:
                dmin *= 0.9
            px, py = rng.uniform(x0, x0 + W), rng.uniform(y0, y0 + H)
            if edge_dist(px, py) < edge + rmin:
                continue
            if any(math.hypot(px - q[0], py - q[1]) < dmin for q in pts):
                continue
            pts.append((px, py))
        holes = []
        for (px, py) in pts:
            nn = min([math.hypot(px - q[0], py - q[1]) for q in pts if q != (px, py)] + [1.0])
            room = min(0.5 * (nn - gap), edge_dist(px, py) - edge)
            eps = rng.uniform(0, 0.25); nmod = rng.choice((2, 3)); ph0 = rng.uniform(0, 2 * math.pi); th = rng.uniform(0, math.pi)
            q = rng.uniform(1.0, amax)
            req = rng.uniform(rmin, rmax)
            a, b = req * math.sqrt(q), req / math.sqrt(q)
            sc = min(1.0, room / (a * (1 + eps)))             # shrink to the available room, keep the shape
            a, b = a * sc, b * sc
            if math.sqrt(a * b) < 0.8 * rmin:
                continue
            holes.append(dict(cx=px, cy=py, a=a, b=b, theta=th, n=nmod, eps=eps, phi0=ph0, rbound=a * (1 + eps)))
        s = torch.full((self.CX.numel(),), 1.0, dtype=torch.float64, device=DEV)
        CX = self.CX.cpu().numpy(); CY = self.CY.cpu().numpy()
        for h in holes:
            dxs, dys = CX - h["cx"], CY - h["cy"]
            rr = np.hypot(dxs, dys); ph = np.arctan2(dys, dxs)
            rlim = np.array([self._hole_r(p_, h["a"], h["b"], h["theta"], h["n"], h["eps"], h["phi0"]) for p_ in ph]) + reach
            s[torch.tensor(rr <= rlim, device=DEV)] = -2.0
        self.seed_info = {"mode": "random", "rng": _i("SEED_RNG", 1), "N_target": N, "N_placed": len(holes), "tries": tries,
                          "holes_nm": [{k: (v * 1e9 if k in ("cx", "cy", "a", "b", "rbound") else v) for k, v in h.items()} for h in holes]}
        log(f"[fdopt:{G.name}] random holes seed (rng {_i('SEED_RNG', 1)}): {len(holes)}/{N} holes, equivalent radius "
            f"{min(math.sqrt(h['a']*h['b']) for h in holes)*1e9:.0f}-{max(math.sqrt(h['a']*h['b']) for h in holes)*1e9:.0f} nm, "
            f"aspect {min(h['a']/h['b'] for h in holes):.1f}-{max(h['a']/h['b'] for h in holes):.1f}")
        return s

    def seed_vtaper(self):
        """V-taper: two straight arms from the input mouth (the full input width on
        the W face) to each E-face output mouth (the output width), solid inside, void elsewhere. RBF amplitudes from the
        signed distance sd to the V outline, s = (sd + cone_c) / L clipped to [-2, 1], so the level set traces the outline
        (phi = smooth-max_i (s_i L - sqrt(d_i^2 + c^2)) -> sd for a 1-Lipschitz sd)."""
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        X, Y = np.meshgrid((np.arange(nx * f) + 0.5) / f, (np.arange(ny * f) + 0.5) / f + G.dlo_y, indexing="ij")
        t = X / nx
        inside = np.zeros(X.shape, dtype=bool)
        (yi0, yi1) = G.in_y
        for p, (yo0, yo1) in G.out_y.items():
            inside |= (Y >= yi0 + t * (yo0 - yi0)) & (Y <= yi1 + t * (yo1 - yi1))
        if os.environ.get("SEED_MODE") == "smoothcross":     # 2026-10-20 (1:3): the W->E guide plus a full-height N->S guide
            for p, (xo0, xo1) in G.out_x.items():
                inside |= (X + G.dlo_x >= xo0) & (X + G.dlo_x <= xo1)
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 0.0) * 1e-9        # the smooth-max level set overshoots the outline by ~1-2 cells
        ci = np.clip(((self.CX.cpu().numpy() / DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0)
        self.seed_info = {"mode": os.environ.get("SEED_MODE", "vtaper"), "inset_nm": _f("VTAPER_INSET_NM", 0.0), "in_y": list(G.in_y), "out_y": {p: list(v) for p, v in G.out_y.items()},
                          "n_solid_rbf": int((s > 0).sum())}
        log(f"[fdopt:{G.name}] V-taper seed: arms from the input mouth {G.in_y} to the outputs {G.out_y}, "
            f"{int((s > 0).sum())}/{s.size} RBFs with positive amplitude")
        return torch.tensor(s, dtype=torch.float64, device=DEV)

    def seed_file(self):
        """SEED_MODE=file: RBF amplitudes from the signed distance to the design-region part of a
        full-mesh mask SEED_FILE (>= 0.5 solid), traced as
        seed_vtaper (s = (sd + cone_c) / L clipped to [-2, 1]) on a 4x sub-cell grid."""
        from scipy import ndimage
        G = self.G
        nx, ny, f = G.dhi_x - G.dlo_x, G.dhi_y - G.dlo_y, 4
        path = os.environ["SEED_FILE"]
        r = np.load(path)
        if r.dtype == np.uint8:
            r = np.unpackbits(r)[:G.nx * G.ny].reshape(G.nx, G.ny)
        inside = np.kron(r[G.dlo_x:G.dhi_x, G.dlo_y:G.dhi_y] >= 0.5, np.ones((f, f), dtype=bool))
        sd = (ndimage.distance_transform_edt(inside) - ndimage.distance_transform_edt(~inside)) / f * DX[0]
        sd = sd - _f("VTAPER_INSET_NM", 0.0) * 1e-9
        ci = np.clip(((self.CX.cpu().numpy() / DX[0] - G.dlo_x) * f).astype(int), 0, nx * f - 1)
        cj = np.clip(((self.CY.cpu().numpy() / DX[1] - G.dlo_y) * f).astype(int), 0, ny * f - 1)
        s = torch.tensor(np.clip((sd[ci, cj] + self.cone_c) / self.L, -2.0, 1.0), dtype=torch.float64, device=DEV)
        # the cone level set cannot follow 1-2 cell edge ripples from the distance map alone (a 10 nm ripple at 190 nm comes
        # out flat) -> least-squares fit of the amplitudes to the mask, beta 8 -> 32 (SEED_FIT iterations, 0 = distance map only)
        T = torch.tensor(r >= 0.5, dtype=torch.float64, device=DEV)
        reg = (slice(G.dlo_x, G.dhi_x), slice(G.dlo_y, G.dhi_y))
        tb = (r >= 0.5)[reg]
        mis0 = int((self.binary(s, legal=True)[reg] != tb).sum())
        n_fit = _i("SEED_FIT", 600)
        if n_fit > 0:
            s = s.clone().requires_grad_(True)
            opt = torch.optim.Adam([s], lr=0.02)
            for it in range(n_fit):
                beta = 8.0 * 4.0 ** min(1.0, it / 300)
                loss = ((project(self.filtered(s), beta, 0.5) - T) ** 2 * G.design_mask).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                with torch.no_grad():
                    s.clamp_(-2.0, 1.0)
            s = s.detach()
        b = self.binary(s, legal=True)
        mis = int((b[reg] != tb).sum())
        self.seed_info = {"mode": "file", "file": path, "inset_nm": _f("VTAPER_INSET_NM", 0.0), "fit_iters": n_fit,
                          "mismatch_cells_distance_map": mis0, "mismatch_cells": mis, "region_cells": int(tb.size),
                          "viol": self.viol(b), "n_solid_rbf": int((s > 0).sum())}
        log(f"[fdopt:{G.name}] file seed {path}: legal mask differs from the file in {mis}/{tb.size} region cells "
            f"(distance map only: {mis0}; fit {n_fit} its), viol {self.viol(b)}")
        return s

    def seed_cross(self):
        """Plain '+' junction: solid bars along the input axis (W -> E) and, with N/S face
        outputs, along the N -> S axis, void elsewhere: RBF amplitude +1 for centres within CROSS_W_NM / 2 + CROSS_REACH_NM of a
        bar axis, -2 elsewhere. CROSS_W_NM defaults to the lead width; CROSS_REACH_NM corrects for the cones of the void
        amplitudes eating into the bar (checked against the blueprint width in the seed preview)."""
        G = self.G
        w = _f("CROSS_W_NM", G.c["win"] * DXNM) * 1e-9
        reach = _f("CROSS_REACH_NM", 0.0) * 1e-9
        yc = 0.5 * (G.in_y[0] + G.in_y[1]) * DX[1]
        on = (self.CY - yc).abs() <= 0.5 * w + reach
        if "N" in G.out_x:
            xc = 0.5 * (G.out_x["N"][0] + G.out_x["N"][1]) * DX[0]
            on = on | ((self.CX - xc).abs() <= 0.5 * w + reach)
        s = torch.where(on, 1.0, -2.0).to(torch.float64)
        self.seed_info = {"mode": "cross", "width_nm": w * 1e9, "reach_nm": reach * 1e9, "n_solid_rbf": int(on.sum())}
        log(f"[fdopt:{G.name}] cross seed: bar width {w*1e9:.0f} nm (+{reach*1e9:.0f} nm reach), {int(on.sum())}/{on.numel()} RBFs solid")
        return s

    @staticmethod
    def _hole_r(ph, a, b, th, nmod, eps, ph0):
        """radius of a rotated, modulated ellipse in direction ph (absolute angle)."""
        p = ph - th
        r = a * b / math.sqrt((b * math.cos(p)) ** 2 + (a * math.sin(p)) ** 2)
        return r * (1 + eps * math.cos(nmod * (ph - ph0)))

    def symm(self, s):
        """mirror-symmetric amplitudes (row j <-> nrbf-1-j about the input centreline): (s + mirror s) / 2."""
        if not self.sym:
            return s
        s2 = s.reshape(self.nrbf, self.nrbf_y)
        s2 = 0.5 * (s2 + s2.flip(1))
        if self.symx:                                   # then x (bitwise D2-symmetric and idempotent in this order)
            s2 = 0.5 * (s2 + s2.flip(0))
        return s2.reshape(-1)

    def rho0(self, s):
        s = self.symm(s)
        G = self.G
        if self.fmargin > 0:                       # FILTER_MARGIN: identical inside the design region, level set on the margin
            x0e, x1e, y0e, y1e = self.ebox
            phi = rbf_phi(s * self.L, self.XCe, self.YCe, self.CX, self.CY, self.cone_c, self.beta_max)
            full = torch.nn.functional.pad(torch.sigmoid(phi / self.width), (y0e, G.ny - y1e, x0e, G.nx - x1e))
            return G.fixed_solid + self.emask * full
        phi = rbf_phi(s * self.L, self.XC, self.YC, self.CX, self.CY, self.cone_c, self.beta_max)
        full = torch.nn.functional.pad(torch.sigmoid(phi / self.width), (G.dlo_y, G.ny - G.dhi_y, G.dlo_x, G.nx - G.dhi_x))
        return G.fixed_solid + G.design_mask * full

    def filtered(self, s):
        return hat_filter(self.rho0(s), self.K, self.pad)

    def legal_full(self, b):
        """legalise a full 0/1 device mask (numpy bool): DRC projection of the whole mask, changes kept inside the design
        region and the DRC band around it (border / lead junctions), everything else as given."""
        if self.drc_curv:
            bp = MW.project_drc(b, self.mw_n, sym=("xy" if getattr(self, "symx", False) else self.sym), nd=self.disk_n)
            bp = np.where(self.band, bp, b)
            # 2026-10-24: clusters project_drc cannot clear (fixed points) get the merge/separate repair; DRC_CLUSTER_FIX=0 = old
            if _i("DRC_CLUSTER_FIX", 1) and not self.sym and MW.violations_drc(bp, self.mw_n, self.disk_n).any():
                bp, _ = MW.repair_clusters(bp, self.mw_n, self.disk_n, allow=self.band)
            return bp
        bp = MW.project_sqn(b, self.mw_n, repair=True)
        return np.where(self.G.design_mask.cpu().numpy() > 0.5, bp, b)

    def legalise(self, hard):
        """legal FULL device mask (torch 0/1, (nx, ny)) for a design blueprint `hard` (design cells only matter): fixed leads +
        blueprint, projected by legal_full (DRC band included)."""
        G = self.G
        fs = G.fixed_solid.cpu().numpy() > 0.5
        dm = G.design_mask.cpu().numpy() > 0.5
        b = fs | (dm & (hard.detach().cpu().numpy() > 0.5))
        return torch.tensor(self.legal_full(b), dtype=hard.dtype, device=hard.device)

    def density(self, s, mode="ste", beta=32.0, eta=0.5):
        """mode 'soft' (projection beta), 'ste' (hard forward, beta-soft gradient), 'legal' (STE whose forward is the
        4x4-legalised blueprint: every step certifiably legal), 'hard'. eta != 0.5: eroded (> 0.5) / dilated (< 0.5)."""
        rt = self.filtered(s)
        soft = project(rt, beta, eta)
        hard = (rt >= eta).to(rt.dtype)
        G = self.G
        if mode == "legal":                          # forward = the legal full mask (band included), gradient via soft
            Lf = self.legalise(hard)
            psi = soft + (Lf - soft).detach()
            rho = G.design_mask * psi + (1.0 - G.design_mask) * Lf
            return clamp_fwd(rho)
        psi = soft if mode == "soft" else (hard if mode == "hard" else soft + (hard - soft).detach())
        rho = G.fixed_solid + G.design_mask * psi + (1.0 - G.fixed_solid - G.design_mask) * EPS
        return clamp_fwd(rho)

    def penalty(self, s):
        rt = self.filtered(s)
        rb = project(rt, self.beta_c, 0.5)
        g_s, g_v, _, _ = constraints(rt, rb, self.c_ind, self.eta_e, self.eta_d, self.cmask)
        return g_s, g_v

    def binary(self, s, legal=False):
        with torch.no_grad():
            r = self.density(s, "hard")
            if legal:
                r = self.legalise((r >= 0.5).to(r.dtype))
            return (r >= 0.5).cpu().numpy()

    def viol(self, b):
        if self.drc_curv:
            return int(MW.violations_drc(b, self.mw_n, self.disk_n).sum())
        return int(MW.violations(b, self.mw_n).sum())


class NGD(torch.optim.Optimizer):
    """Normalised steepest descent (2026-10-31, OPTIM=ngd): s <- s - lr g / max|g|, i.e. the most sensitive cone amplitude
    moves by lr and every other one in proportion to its own gradient (optional heavy-ball momentum NGD_MOM). Adam moves
    every amplitude by ~lr whatever its gradient (coordinate-wise normalisation), so near a good design the edges of the
    legalised mask drift coherently until whole runs of edge cells flip."""

    def __init__(self, params, lr, momentum=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self, closure=None):
        for gr in self.param_groups:
            for p in gr["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if gr["momentum"] > 0:
                    st = self.state[p]
                    buf = st.get("buf")
                    st["buf"] = buf = g.clone() if buf is None else buf.mul_(gr["momentum"]).add_(g)
                    g = buf
                m = g.abs().max()
                if m > 0:
                    p.add_(g / m, alpha=-gr["lr"])


def make_opt(params, lr):
    """OPTIM adam (default) | ngd"""
    if os.environ.get("OPTIM", "adam") == "ngd":
        return NGD(params, lr=lr, momentum=_f("NGD_MOM", 0.0))
    return torch.optim.Adam(params, lr=lr)


# ============================================================================================ campaign
class Campaign:
    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = Geometry(name)
        self.D = Design(self.G)
        G = self.G
        log(f"[fdopt:{name}] mesh {G.nx}x{G.ny} @ {DXNM:.0f} nm, design {G.c['SX']}x{G.c['SY']} cells at x[{G.dlo_x},{G.dhi_x}) "
            f"y[{G.dlo_y},{G.dhi_y}), in_y {G.in_y}, outs {G.out_y} {G.out_x}, ports {G.port_reg}, x_in {G.x_in}, x_out {G.x_out}")
        t0 = time.time()
        self.state = make_state(G.rho_ref)
        self.S = Solver(G, self.state)
        log(f"[fdopt:{name}] state + operators {time.time()-t0:.1f}s; freqs {self.S.freqs}")
        self.calibrate()
        json.dump({**G.summary(), "calib": self.calib}, open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)
        # fixed-geometry legality: an all-solid and an all-void design must certify clean (else the envelope itself
        # creates sub-40 nm features with the leads/outline)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            bl = self.D.legal_full(b)
            log(f"[fdopt:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} DRC cells raw, {self.D.viol(bl)} after "
                f"legalisation ({int((bl != b).sum())} cells changed, {int(((bl != b) & ~self.D.band).sum())} outside the band)"
                f" | rule: {f'40 nm width + {self.D.disk_n * DXNM / 2:g} nm min radius' if self.D.drc_curv else '40 nm width'}")

    # ---------------------------------------------------------------------------------------- reference / drives
    def calibrate(self):
        G, S = self.G, self.S
        S.setup(G.rho_ref)
        self.masks, self.P_inc, self.calib = {}, {}, {}
        rho = G.rho_ref
        for f in S.freqs:
            chs = [ch for ch in G.c["channels"] if ch["f0"] == f]
            if any(ch["drive"] in ("m1", "m2") for ch in chs):
                A = line_masks(G, 1); B = line_masks(G, 2)
                with torch.no_grad():
                    xa = S.solve(rho, f, *A, key="refA", tol=1e-10)
                    xb = S.solve(rho, f, *B, key="refB", tol=1e-10)
                lo, hi = G.in_y
                xs = slice(G.s0 + 60, G.x_in)
                def snap(x):
                    return torch.cat([x[0][xs, lo:hi + 1], x[1][xs, lo:hi + 1]], 1).cpu().numpy()
                Ca, Cb = snap(xa), snap(xb)
                z, amps, res = pencil(np.concatenate([Ca, Cb], 1), 2)
                k = 1j * np.log(z) / DX[0]
                order = np.argsort(-k.real)                  # mode 1 = larger k (fundamental)
                z, k = z[order], k[order]
                ns = Ca.shape[1]
                aA, aB = amps[order][:, :ns], amps[order][:, ns:]
                u = [aA[j] / np.linalg.norm(aA[j]) for j in range(2)]
                Cm = np.array([[np.vdot(u[i], aA[i]), np.vdot(u[i], aB[i])] for i in range(2)])
                col = [abs(np.vdot(u[i], aB[i])) / (np.linalg.norm(aB[i]) + 1e-300) for i in range(2)]
                coef = np.linalg.solve(Cm, np.eye(2))      # column j: drive weights launching pure mode j
                for j, lab in enumerate(("m1", "m2")):
                    self.masks[lab] = combine_masks([(coef[0, j], A), (coef[1, j], B)])
                self.calib[f"modes@{f/1e9:g}"] = {"k": [[float(v.real), float(v.imag)] for v in k], "pencil_resid": res,
                                                  "launch_matrix": [[[float(v.real), float(v.imag)] for v in row] for row in Cm],
                                                  "profile_collinearity": col}
                self.mode_u = u; self.mode_z = z
                log(f"[fdopt:{self.name}] {G.c['win'] * DXNM:.0f}-nm lead modes @ {f/1e9:g} GHz: k = {k[0].real:.4e}{k[0].imag:+.2e}j, "
                    f"{k[1].real:.4e}{k[1].imag:+.2e}j  pencil resid {res:.1e}  A/B profile collinearity {col[0]:.4f}/{col[1]:.4f}")
            for ch in chs:
                if ch["drive"] == "even":
                    self.masks[ch["name"]] = line_masks(G, 1)
                else:
                    self.masks[ch["name"]] = self.masks[ch["drive"]]
                with torch.no_grad():
                    x = S.solve(rho, f, *self.masks[ch["name"]], key="ref" + ch["name"], tol=1e-10)
                    WD = G.alpha * node_rho(rho) * (x[0].abs() ** 2 + x[1].abs() ** 2)
                    P = float(WD[G.x_in:].sum())
                self.P_inc[ch["name"]] = P
                if _i("KEEP_REF", 0):
                    self.ref_x = getattr(self, "ref_x", {})
                    self.ref_x[ch["name"]] = x.detach().cpu().numpy()
                info = {"P_inc": P, "f0": f}
                if ch["drive"] in ("m1", "m2"):           # purity of the eigenmode drive in the reference
                    lo, hi = G.in_y
                    xs = slice(G.s0 + 60, G.x_in)
                    Cx = torch.cat([x[0][xs, lo:hi + 1], x[1][xs, lo:hi + 1]], 1).cpu().numpy()
                    V = np.stack([self.mode_z[j] ** np.arange(Cx.shape[0]) for j in range(2)], 1)
                    am = np.linalg.lstsq(V, Cx, rcond=None)[0]
                    pw = (np.abs(am) ** 2).sum(1)
                    info["mode_power_fraction"] = (pw / pw.sum()).tolist()
                    log(f"[fdopt:{self.name}] drive {ch['name']}: launched mode power fractions {info['mode_power_fraction']}")
                # the straight reference is also the absorber check: power left of x_in beyond the source must be ~0 net
                self.calib[ch["name"]] = info
                log(f"[fdopt:{self.name}] channel {ch['name']} ({f/1e9:g} GHz, drive {ch['drive']}): P_inc = {P:.4e}")
        S.x0 = {}
        S.release()

    # ---------------------------------------------------------------------------------------- one evaluation
    def evaluate(self, rho, want_grad=True, tol=None, keep_fields=False):
        G, S = self.G, self.S
        S.setup(rho.detach())
        J = 0.0
        res, fields, stats = {}, {}, {}
        for ch in G.c["channels"]:
            st = {}
            x = S.solve(rho, ch["f0"], *self.masks[ch["name"]], key=ch["name"], tol=tol, stats=st)
            r = readout(G, x, rho, self.P_inc[ch["name"]])
            for p, (tgt, w) in ch["targets"].items():
                J = J + w * (r["T"][p] - tgt) ** 2
            res[ch["name"]] = {"T": {p: float(v.detach()) for p, v in r["T"].items()}, "R": float(r["R"].detach()),
                               "loss": float(r["loss"].detach())}
            stats[ch["name"]] = st
            if keep_fields:
                fields[ch["name"]] = x.detach().cpu().numpy().astype(np.complex64)
        return J, res, stats, fields

    # ---------------------------------------------------------------------------------------- optimisation
    def run(self):
        G, D = self.G, self.D
        smoke = _i("SMOKE", 0)
        betas1 = [float(b) for b in os.environ.get("BETA1", "4,8,16").split(",")]   # p1 continuation, equal thirds
        # P1_MODE=ste: p1 sees the binary design from step 0 (the beta continuation then only shapes the STE gradient)
        phases = [dict(name="p1-cont", steps=_i("N1", 120), lr=_f("LR1", 0.05), mode=os.environ.get("P1_MODE", "soft"), beta=betas1[0]),
                  dict(name="p2-bin", steps=_i("N2", 60), lr=_f("LR2", 0.05), mode="ste", beta=32.0),
                  dict(name="p3-settle", steps=_i("N3", 60), lr=_f("LR3", 0.015), mode="ste", beta=32.0)]
        if _i("N4", 0) > 0:      # optional legal polish: the physics sees the 4x4-legalised design at every step
            phases.append(dict(name="p4-legal", steps=_i("N4", 40), lr=_f("LR4", 0.01), mode="legal", beta=32.0))
        GC_W, GC_START, GC_RAMP = _f("GC_W", 2.0), _i("GC_START", 20), _i("GC_RAMP", 10)
        ck_path = os.path.join(self.out, "ckpt.pt")
        hist_path = os.path.join(self.out, "history.json")
        if os.path.exists(ck_path):
            ck = torch.load(ck_path, map_location=DEV, weights_only=False)
            log(f"[fdopt:{self.name}] RESUME from phase {ck['phase']} step {ck['step']}")
            eq = getattr(getattr(self, "S", None), "eq", None)
            if eq is not None and ck.get("eq_last") is not None:   # non-uniform equilibria: resume the warm-started
                eq.last = ck["eq_last"].to(DEV)                    # equilibrium (a cold Newton start can stall)
        else:
            ck = {"phase": 0, "step": 0, "s": D.seed(), "opt": None, "best": {}, "hist": [], "gstep": 0}
            if os.environ.get("INIT_S"):     # continue a finished design (its final_s.npy) from phase START_PHASE, e.g. to
                ck["s"] = torch.tensor(np.load(os.environ["INIT_S"]), dtype=ck["s"].dtype, device=DEV)  # re-legalise under a
                ck["phase"] = [p["name"] for p in phases].index(os.environ.get("START_PHASE", "p4-legal"))  # new DRC rule
                log(f"[fdopt:{self.name}] INIT_S {os.environ['INIT_S']} -> start at {phases[ck['phase']]['name']}")
            np.save(os.path.join(self.out, "seed_binary.npy"), D.binary(ck["s"]))
            if getattr(D, "seed_info", None):
                json.dump(D.seed_info, open(os.path.join(self.out, "seed.json"), "w"), indent=1)
        hist = ck["hist"]
        s = ck["s"].clone().requires_grad_(True)
        # LR_DECAY: lr falls geometrically to lr*LR_DECAY over every phase; BEST_HANDOFF: a phase starts from the best s of the
        # previous one (both off by default)
        lr_decay, handoff = _f("LR_DECAY", 1.0), _i("BEST_HANDOFF", 0)
        # ROBUST_ETA: J_phys = mean over the nominal design and its STE variants thresholded at 0.5 -/+ ROBUST_ETA (dilated /
        # eroded edges, ~ROBUST_ETA * pi R / 3 cells for the cone filter); 0 = nominal only (default)
        rob = _f("ROBUST_ETA", 0.0)
        # DRC_PULL_W: gradual legalisation for STE phases. Each step the blueprint is legalised (legal_full) and the cells the
        # legaliser would change are pulled toward their legal value, P = sum over those design cells of (soft - legal)^2
        # (soft = projection at DRC_PULL_BETA, broader than the STE beta so slivers well past the threshold still get
        # gradient). Weight ramps linearly 0 -> DRC_PULL_W over DRC_PULL_RAMP global steps from DRC_PULL_START. While the
        # pull is on, best-J is ranked with the full weight (J_phys + W*P) and restarts at the first pulled step of a phase,
        # so phase hand-offs never fall back to a pre-pull design. Default 0 = off.
        pull_W, pull_start, pull_ramp = _f("DRC_PULL_W", 0.0), _i("DRC_PULL_START", 0), max(1, _i("DRC_PULL_RAMP", 60))
        pull_beta = _f("DRC_PULL_BETA", 8.0)
        # ACCEPT=gll (2026-10-31): safeguarded Adam. Plain Adam takes every step, so a run can climb out of a good design and
        # wander (earlier runs lost their best design of a phase and needed the best-of-phase restore). With
        # ACCEPT set, every evaluation is a TRIAL of the Adam step proposed from the last ACCEPTED design. Non-monotone
        # acceptance (Grippo, Lampariello & Lucidi 1986): the trial is accepted if its objective does not exceed the LARGEST
        # of the last ACC_WIN accepted objectives (relative tolerance ACC_TOL, all re-weighted with the current penalty
        # weights), so Adam may cross small bumps but the window maximum can only fall. A rejected trial rolls back the
        # DESIGN only (ACC_KEEP=1, default): its gradient, evaluated at the trial point, still enters the Adam moments, so the
        # next proposal from the accepted design differs (gradient sampling around a point of the piecewise-constant
        # legalised-mask objective). The step size follows the pre-declared schedule (ACC_SHRINK >= 1, default). Each phase
        # continues from the last accepted design of the previous one and reports its last accepted design: nothing is
        # restored. The first evaluation of a phase (and of every new beta in soft continuation) is the new baseline.
        # Variants that FAILED in an earlier test (straight seed), kept for the record: ACCEPT=mono (window 1, Adam state rolled back,
        # step x0.5 per rejection) stalled at J .87 by step 13 (step .05 -> 7e-4); ACCEPT=gll with ACC_KEEP=0 ACC_SHRINK=0.5
        # stalled at J .500 from step 23 (every small step flips the one cone the straight-through gradient gets wrong).
        # ACC_KEEP=1 from that stalled state: J .500 -> .233 in 16 steps (9 accepted).
        acc_mode = os.environ.get("ACCEPT", "0")
        mono = acc_mode in ("mono", "gll")
        acc_win = 1 if acc_mode == "mono" else _i("ACC_WIN", 5)
        acc_keep = os.environ.get("ACC_KEEP", "0" if acc_mode == "mono" else "1") == "1"
        acc_tol = _f("ACC_TOL", 1e-6)
        acc_shrink = _f("ACC_SHRINK", 0.5 if acc_mode == "mono" else 1.0)
        acc_grow = _f("ACC_GROW", 2.0)
        acc_reset = _i("ACC_RESET", 2 if acc_mode == "mono" else 0)
        for pi in range(ck["phase"], len(phases)):
            ph = phases[pi]
            start = ck["step"] if pi == ck["phase"] else 0
            prev = ck["best"].get(phases[pi - 1]["name"], {}) if pi > 0 else {}
            if handoff and start == 0 and "s" in prev:
                with torch.no_grad():
                    s.copy_(prev["s"].to(s.device))
                log(f"[fdopt:{self.name}] {ph['name']} starts from the best of {phases[pi - 1]['name']} (step {prev['step']}, J {prev['J']:.4f})")
            opt = make_opt([s], ph["lr"])
            if ck.get("opt") is not None and pi == ck["phase"]:
                opt.load_state_dict(ck["opt"])
            best = ck["best"].get(ph["name"], {"J": float("inf"), "J_legal": float("inf")})
            # monotone acceptance state: the accepted design, its objective parts and clipped gradient, the Adam state
            # before that gradient was applied, the current step size (resumed from the checkpoint inside a phase)
            acc = ck.get("acc") if (mono and pi == ck["phase"] and start > 0) else None
            lr_a = ck.get("eta", ph["lr"]) if acc is not None else ph["lr"]
            log(f"[fdopt:{self.name}] === {ph['name']}: steps {start}..{ph['steps']}, lr {ph['lr']} (x{lr_decay} over the phase), "
                f"{ph['mode']} beta {ph['beta']} optim {os.environ.get('OPTIM', 'adam')}" + (f" | ACCEPT={acc_mode} window {acc_win} keep {int(acc_keep)} tol {acc_tol:g} "
                                                      f"shrink {acc_shrink:g} grow {acc_grow:g} reset {acc_reset}" if mono else ""))
            for step in range(start, ph["steps"]):
                t0 = time.time()
                if ph["name"] == "p1-cont":                  # beta continuation; best-J restarts at every beta change
                    b_now = betas1[min(len(betas1) - 1, step * len(betas1) // ph["steps"])]
                    if ph["mode"] == "soft" and best.get("beta", b_now) != b_now:   # STE J is comparable across beta
                        best = {"J": float("inf"), "J_legal": float("inf"), "beta": b_now}
                    ph["beta"] = b_now
                    best["beta"] = b_now
                gstep = ck["gstep"]
                w_gc = 0.0 if (pi == 0 and gstep < GC_START) else GC_W * (min(1.0, (gstep - GC_START + 1) / GC_RAMP) if pi == 0 else 1.0)
                opt.zero_grad()
                res_rob, J_rob = {}, 0.0
                # robust: dilated + eroded STE variants (legal phase: plain STE), each back-propagated before the next
                # evaluate, which resets the solver's operator and preconditioner
                for eta in ((0.5 - rob, 0.5 + rob) if rob > 0 else ()):
                    m_v = "ste" if ph["mode"] == "legal" else ph["mode"]
                    Jr, res_rob[f"{eta:.3f}"], _, _ = self.evaluate(D.density(s, m_v, ph["beta"], eta=eta))
                    (Jr / 3.0).backward()
                    J_rob += float(Jr.detach()) / 3.0
                rho = D.density(s, ph["mode"], ph["beta"])
                Jp, res, stats, _ = self.evaluate(rho)
                if rob > 0:
                    Jp = Jp / 3.0 + J_rob
                g_s, g_v = D.penalty(s)
                J = Jp + w_gc * (g_s + g_v)
                w_pull = pull_W * min(1.0, max(0, gstep - pull_start + 1) / pull_ramp) if ph["mode"] == "ste" else 0.0
                n_pull, P_pull = 0, 0.0
                if w_pull > 0:
                    if not best.get("pull"):
                        best = {"J": float("inf"), "J_legal": float("inf"), "pull": True, **({"beta": best["beta"]} if "beta" in best else {})}
                    rt_p = D.filtered(s)
                    hard_p = (rt_p >= 0.5).to(rt_p.dtype)
                    with torch.no_grad():
                        Lf = D.legalise(hard_p)
                        mis = ((Lf != hard_p) & (G.design_mask > 0.5)).to(rt_p.dtype)
                    n_pull = int(mis.sum())
                    Pp = ((project(rt_p, pull_beta, 0.5) - Lf) ** 2 * mis).sum()
                    P_pull = float(Pp.detach())
                    J = J + w_pull * Pp
                s_now = s.detach().clone()
                b = D.binary(s_now, legal=(ph["mode"] == "legal"))
                v = D.viol(b)
                t1 = time.time()
                J.backward()
                gnorm = float(torch.nn.utils.clip_grad_norm_([s], 2.0))
                cap = ph["lr"] * lr_decay ** (step / max(1, ph["steps"] - 1))     # pre-declared step-size schedule
                Jv, Jpv = float(J.detach()), float(Jp.detach())
                accepted, lr_trial, reset_now = True, (acc["lr_prop"] if acc is not None else None), False
                if mono:
                    pen_now = float(g_s.detach()) + float(g_v.detach())
                    if acc is not None and acc.get("beta") == ph["beta"]:
                        # window of accepted designs, re-weighted with the current penalty weights
                        J_ref = max(a_[0] + w_gc * a_[1] + w_pull * a_[2] for a_ in acc["win"])
                        accepted = Jv <= J_ref + acc_tol * abs(J_ref)
                    if accepted:
                        lr_a = min(lr_a * acc_grow, cap) if acc is not None else min(lr_a, cap)
                        win = (acc["win"] if (acc is not None and acc.get("beta") == ph["beta"]) else []) + [(Jpv, pen_now, P_pull)]
                        acc = {"s": s_now.clone(), "Jp": Jpv, "pen": pen_now, "P": P_pull, "g": s.grad.detach().clone(),
                               "beta": ph["beta"], "nrej": 0, "opt": copy.deepcopy(opt.state_dict()), "win": win[-acc_win:]}
                    else:                                         # discard the trial, roll back, shorter step
                        acc["nrej"] += 1
                        lr_a = lr_a * acc_shrink
                        if acc_reset > 0 and acc["nrej"] % acc_reset == 0:
                            opt = torch.optim.Adam([s], lr=lr_a)  # fresh moments: next step = sign step on the
                            acc["opt"] = copy.deepcopy(opt.state_dict())  # accepted design's own gradient
                            reset_now = True
                        elif not acc_keep:
                            opt.load_state_dict(acc["opt"])
                    if acc_shrink >= 1.0:
                        lr_a = cap
                    with torch.no_grad():
                        s.copy_(acc["s"])
                    if not (acc_keep and not accepted) or reset_now:   # keep: the trial gradient feeds the moments
                        s.grad = acc["g"].clone()
                    acc["lr_prop"] = lr_a
                    for g in opt.param_groups:
                        g["lr"] = lr_a
                else:
                    for g in opt.param_groups:
                        g["lr"] = cap
                opt.step()
                t2 = time.time()
                rec = {"phase": ph["name"], "step": step, "gstep": gstep, "J": Jv, "J_phys": Jpv, "g_s": float(g_s.detach()), "g_v": float(g_v.detach()),
                       "w_gc": w_gc, "viol": v, "gnorm": gnorm, "res": res, "t_fwd": t1 - t0, "t_bwd": t2 - t1,
                       "t_setup": self.S.t_setup, "iters": {k: [st.get("fwd_iters"), st.get("adj_iters")] for k, st in stats.items()},
                       "gray": float(((rho.detach() > 0.05) & (rho.detach() < 0.95)).double().mul(G.design_mask).sum() / G.design_mask.sum())}
                if mono:
                    rec.update(accepted=bool(accepted), lr_trial=lr_trial, lr_next=float(lr_a), nrej=int(acc["nrej"]))
                if w_pull > 0:
                    rec.update(pull_w=w_pull, pull_n=n_pull, pull_P=P_pull)
                    Jv = Jv + (pull_W - w_pull) * P_pull             # rank with the full pull weight
                hist.append(rec)
                if (mono and accepted) or (not mono and Jv < best["J"]):      # mono: best = last accepted design
                    best.update(J=Jv, step=step, s=s_now.cpu(), res=res, viol=v)
                    np.save(os.path.join(self.out, f"{ph['name']}_s_best.npy"), s_now.cpu().numpy())
                if v == 0 and ph["mode"] != "soft" and ((mono and accepted) or (not mono and Jpv < best["J_legal"])):
                    best.update(J_legal=Jpv, step_legal=step, s_legal=s_now.cpu(), res_legal=res)
                    np.save(os.path.join(self.out, f"{ph['name']}_s_best_legal.npy"), s_now.cpu().numpy())
                Ts = " ".join(f"{k}:" + "/".join(f"{p}{val:.3f}" for p, val in r_["T"].items()) + f" R{r_['R']:.3f}" for k, r_ in res.items())
                if res_rob:
                    rec["res_rob"] = res_rob
                    Ts += " | rob " + " ".join(f"{e}:" + "/".join(f"{next(iter(r_['T'].values())):.3f}" for r_ in rr.values())
                                               for e, rr in res_rob.items())
                if w_pull > 0:
                    Ts += f" | pull {n_pull} cells P {P_pull:.1f} x{w_pull:.1e}"
                its = " ".join(f"{k}:{a}/{b_}" for k, (a, b_) in rec["iters"].items())
                rec["beta"] = ph["beta"]
                acc_s = (f" {'ACC' if accepted else 'rej'} lr {(lr_trial or 0.0):.2e}->{lr_a:.2e}" if mono else "")
                log(f"  {ph['name']} {step:3d} b{ph['beta']:.0f}{acc_s} J={Jv:.4f} Jp={Jpv:.4f} gc={float(g_s.detach())+float(g_v.detach()):.3e}*{w_gc:.2f} viol={v} gray={rec['gray']:.3f} | {Ts} | "
                    f"it {its} | gn {gnorm:.2e} | {t1-t0:.1f}+{t2-t1:.1f}s (setup {self.S.t_setup:.1f})")
                if step % _i("SNAP_EVERY", 10) == 0 or step == ph["steps"] - 1:
                    np.save(os.path.join(self.out, f"snap_{ph['name']}_{step:03d}.npy"), np.packbits(b))
                    if os.environ.get("SNAP_RAW", "0") == "1":                 # diagnostics: the blueprint before legalisation
                        np.save(os.path.join(self.out, f"snapraw_{ph['name']}_{step:03d}.npy"), np.packbits(D.binary(s_now)))
                ck.update(phase=pi, step=step + 1, s=s.detach().clone(), opt=opt.state_dict(), hist=hist, gstep=gstep + 1)
                if mono:
                    ck.update(acc=acc, eta=lr_a)
                eq = getattr(getattr(self, "S", None), "eq", None)
                if eq is not None and eq.last is not None:
                    ck["eq_last"] = eq.last.detach().clone()
                ck["best"][ph["name"]] = best
                torch.save(ck, ck_path + ".tmp"); os.replace(ck_path + ".tmp", ck_path)
                if step % 5 == 0 or step == ph["steps"] - 1:
                    json.dump(hist, open(hist_path, "w"), default=float)
                    self.commit()
                del J, Jp, rho, g_s, g_v
                if smoke and step >= smoke - 1:
                    break
            # promote the best-J design of this phase into the next one (legacy rule; ACCEPT: the last accepted design)
            s = best["s"].to(DEV).clone().requires_grad_(True) if "s" in best else s
            ck.update(phase=pi + 1, step=0, opt=None, s=s.detach().clone())
            torch.save(ck, ck_path + ".tmp"); os.replace(ck_path + ".tmp", ck_path)
            json.dump(hist, open(hist_path, "w"), default=float)
            self.commit()
        self.finalize(ck)

    # ---------------------------------------------------------------------------------------- final design
    def finalize(self, ck):
        G, D = self.G, self.D
        last = "p4-legal" if "p4-legal" in ck["best"] else "p3-settle"
        bl = ck["best"].get(last, {})
        legal_fwd = last == "p4-legal"
        if "s_legal" in bl:
            s_fin, src = bl["s_legal"].to(DEV), f"{last} best legal step {bl['step_legal']}"
        else:
            src = "p3-settle best-J (not legal) -> 4x4 open/close projection"
            s_fin = bl.get("s", ck["s"]).to(DEV)
        with torch.no_grad():
            b = D.binary(s_fin, legal=legal_fwd)
            v0 = D.viol(b)
            if v0 > 0:
                b = D.legal_full(b)                              # DRC band (border / lead junctions) included
            rho = torch.tensor(np.where(b, 1.0, EPS), dtype=torch.float64, device=DEV)
            v = D.viol(b)
            Jp, res, stats, fields = self.evaluate(rho, tol=1e-10, keep_fields=True)
        out = {"source": src, "viol_before": v0, "viol": v, "J_phys": float(Jp), "res": res,
               "iters": {k: st.get("fwd_iters") for k, st in stats.items()}, "P_inc": self.P_inc, "calib": self.calib}
        np.save(os.path.join(self.out, "final_rho.npy"), rho.cpu().numpy().astype(np.float32))
        np.savez_compressed(os.path.join(self.out, "final_fields.npz"), **fields)
        np.save(os.path.join(self.out, "final_s.npy"), s_fin.cpu().numpy())
        json.dump(out, open(os.path.join(self.out, "final.json"), "w"), indent=1, default=float)
        log(f"[fdopt:{self.name}] FINAL ({src}): viol {v0}->{v}, J_phys {float(Jp):.4f}, {res}")
        self.commit()
        log(f"FDOPT_DONE {self.name}")

    def commit(self):
        cb = getattr(self, "commit_cb", None)
        if cb is not None:
            try:
                cb()
            except Exception as e:  # pragma: no cover
                log(f"[fdopt] volume commit failed: {e!r}")


if __name__ == "__main__":
    name, outdir = sys.argv[1], sys.argv[2]
    Campaign(name, outdir).run()
