"""Nonlinear spin-wave power router: passive YIG FVMSW device, carrier 2.7 GHz, one input, two
outputs; low power -> A, high power -> B at the same frequency and bias; 0.5 um x 1 um design region, 40 nm minimum feature.
Physics: full nonlinear LLG in the time domain (nmag/tdllg.py: NeuralMag's exchange + demag discretisation, RK4, |m| = 1),
gradient by the checkpointed discrete adjoint. Design parameterisation, filters, Zhou constraints, STE/legal phases and the
finalisation are those of scripts/fdopt/fdopt.py (RouterCampaign subclasses fdopt.Campaign; only the physics changes).

Geometry ("router"): the verified half-area demultiplexer layout (0.5 x 1 um region, 300 nm leads, outputs flush
with the region's top (B) and bottom (A) edges, ports 500 nm after the region, 1.5 um plain lead, 6 um quartic pads), source
1 um before the region. 300 nm leads at 2.7 GHz: single-mode, lambda 1.23 um, v_g ~360 m/s (runs/nlr/dispersion.json).

Readout (per channel = drive level a, in units of the linear-campaign amplitude H0 = 0.01 Ms): lock-in phasor x of
(m_x, m_y) at f0 over the last WIN of CYC cycles (raised-cosine ramp over RAMP cycles); calorimetric carrier power
T_p = sum_port alpha rho |x|^2 / P_inc(a), P_inc(a) from the straight lead at the SAME drive level (nonlinear, so not
a^2 P_inc(1)), R = 1 - D_in / P_inc, as fdopt.readout. Harmonics are not counted as transmission (they are reported).

Usage:
  python nlr_router.py calib <outdir>        straight-lead amplitude sweep (env AMPS "1+2+..", CYC, WIN)
  python nlr_router.py run <outdir>          optimisation campaign (env A_LO, A_HI, CYC, WIN, N1..N4, SEED_MODE, ...)
"""
import os, sys, json, math, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fdopt as F
from nmag import tdllg as T

_f, _i, log = F._f, F._i, F.log
F0 = _f("NLR_F0", 2.7e9)
F.DEVICES["router"] = dict(SX=50, SY=100, win=30, outs={"B": (35, 30), "A": (-35, 30)}, corner=0, nrbf=20, hole_n=2,
                           padL=600, padR=600, src_gap=100, out_len=150, margin_y=14, flush_outs=True,
                           channels=[dict(name="L", f0=F0, drive="even", targets={"A": (1.0, 1.0), "B": (0.0, 1.0)}),
                                     dict(name="H", f0=F0, drive="even", targets={"B": (1.0, 1.0), "A": (0.0, 1.0)})])
# router350: single-mode 350 nm leads, region 0.5 x 1.1 um so the flush outputs keep the 400 nm gap (as demux_h350), port planes 1 um after
# the region (outmon 100, as all 350 nm devices), quartic pads NLR_PAD cells on both sides (TD calibration runs/nlr/calib350*).
# NLR_SX = region length along the propagation direction in cells (2026-10-23: longer regions for the 40 nm radius rule).
F.DEVICES["router350"] = dict(SX=_i("NLR_SX", 50), SY=110, win=35, outs={"B": (35, 35), "A": (-35, 35)}, corner=0, nrbf=20, hole_n=2,
                              padL=_i("NLR_PAD", 300), padR=_i("NLR_PAD", 300), src_gap=100, out_len=150, margin_y=14,
                              flush_outs=True, outmon=100, channels=F.DEVICES["router"]["channels"])
WANT = {"L": ("A", "B"), "H": ("B", "A")}           # (target port, wrong port)
MU0 = 1.25663706212e-06
VNODE = F.DX[0] * F.DX[1] * F.DX[2]


def dtype_env():
    return getattr(torch, os.environ.get("NLR_DTYPE", "float32"))


class TDInst:
    """time-domain instrument on geometry G at f0: drive ramp, steps per period, lock-in windows, calorimetric readout."""

    def __init__(self, G, f0=F0, dtype=None, cyc=None, win=None, ramp=None):
        self.G, self.f0 = G, f0
        self.dtype = dtype or dtype_env()
        self.cyc, self.win, self.ramp = cyc or _i("CYC", 100), win or _i("WIN", 20), ramp or _i("RAMP", 10)
        self.state = F.make_state(G.rho_ref)
        mc, ms = F.line_masks(G, 1)
        self.sys = T.NLLLG(self.state, G.alpha, F.BIAS, mc, ms, f0, dtype=self.dtype)
        solid = (G.fixed_solid + G.design_mask).clamp(min=F.EPS, max=1.0)
        lam = self.sys.spectral_radius(solid.to(self.dtype))
        Tp = 1.0 / f0
        self.spp = _i("SPP", 0) or int(math.ceil(lam * Tp / _f("LAMDT", 2.5)))
        self.sys.spp, self.sys.dt = self.spp, Tp / self.spp
        self.Tp = Tp
        self.seg = _i("SEG", 40)
        log(f"[nlr] TD instrument: mesh {G.nx}x{G.ny}, f0 {f0/1e9:g} GHz, spectral radius {lam:.3e} rad/s -> {self.spp} RK4 steps/period "
            f"(|lam dt| {lam*Tp/self.spp:.2f}), {self.cyc} cycles (ramp {self.ramp}, lock-in last {self.win}), {self.dtype}")

    def env(self, a, burst=None):
        R, Tp = self.ramp * self.Tp, self.Tp
        if burst is None:
            return lambda t: a if t >= R else a * 0.5 * (1 - math.cos(math.pi * t / R))
        t_on, t_off, tr = burst
        def e(t):
            if t < t_on or t > t_off + tr:
                return 0.0
            if t < t_on + tr:
                return a * 0.5 * (1 - math.cos(math.pi * (t - t_on) / tr))
            if t > t_off:
                return a * 0.5 * (1 + math.cos(math.pi * (t - t_off) / tr))
            return a
        return e

    def lock(self, c0, c1, hs=(1,)):
        return T.LockIn(self.sys, c0 * self.spp, c1 * self.spp, hs)

    def phasor(self, rho, a, grad=True):
        """fundamental phasor (2, nxn, nyn) complex over the last ``win`` cycles; differentiable in rho if grad."""
        steps = self.cyc * self.spp
        lk = self.lock(self.cyc - self.win, self.cyc)
        if grad:
            X = T.TDSolve.apply(rho, self.sys, steps, self.env(a), lk, self.seg)
        else:
            X = T.run_forward(self.sys, rho.detach().to(self.dtype), steps, self.env(a), lk)["phasor"][1]
        X = X.to(torch.float64)
        return torch.complex(X[0], X[1])

    def windows(self):
        """objective windows: the last NWIN windows of ``win`` cycles (a design must perform in all of them: settled)."""
        nw = _i("NWIN", 2)
        return [(self.cyc - (j + 1) * self.win, self.cyc - j * self.win) for j in range(nw - 1, -1, -1)]

    def phasors(self, rho, a, grad=True):
        """list of fundamental phasors (2, nxn, nyn) complex, one per objective window (oldest first)."""
        steps = self.cyc * self.spp
        lks = [self.lock(c0, c1) for c0, c1 in self.windows()]
        if grad:
            X = T.TDSolve.apply(rho, self.sys, steps, self.env(a), lks, self.seg)
        else:
            X = torch.stack([ph[1] for ph in T.run_forward(self.sys, rho.detach().to(self.dtype), steps, self.env(a), lks)["phasor"]])
        X = X.to(torch.float64)
        return [torch.complex(X[i, 0], X[i, 1]) for i in range(X.shape[0])]

    def diag(self, rho, a, hs=(1, 2, 3)):
        """no-grad run with two consecutive windows (stationarity) and harmonics on the last one."""
        W = self.win
        locks = [self.lock(self.cyc - 2 * W, self.cyc - W), self.lock(self.cyc - W, self.cyc, hs)]
        r = T.run_forward(self.sys, rho.detach().to(self.dtype), self.cyc * self.spp, self.env(a), locks)
        to_c = lambda X: torch.complex(X[0].to(torch.float64), X[1].to(torch.float64))
        return {"x_prev": to_c(r["phasor"][0][1]), "x": {h: to_c(r["phasor"][1][h]) for h in hs}, "m": r["m"]}

    def wd(self, x, rho, h=1):
        """carrier (h=1) or harmonic dissipation density (proportional to alpha rho |dm/dt|^2 = alpha rho h^2 w^2 |x|^2 / 2)."""
        return self.G.alpha * F.node_rho(rho) * (h ** 2) * (x[0].abs() ** 2 + x[1].abs() ** 2)

    def watts(self, D):
        """sum alpha rho |x|^2 (carrier) -> physical dissipated power in W: (mu0 Ms / gamma') (w^2 / 2) V_node."""
        return D * MU0 * F.Ms / T.GAMMA_PRIME * (2 * math.pi * self.f0) ** 2 / 2 * VNODE


def straight_P(inst, a, grad=False):
    G = inst.G
    x = inst.phasor(G.rho_ref, a, grad=False)
    return float(inst.wd(x, G.rho_ref)[G.x_in:].sum()), x


# ============================================================================================ calibration
def calib(outdir):
    os.makedirs(outdir, exist_ok=True)
    G = F.Geometry(os.environ.get("NLR_DEVICE", "router"))
    cyc = _i("CYC", 160)
    inst = TDInst(G, cyc=cyc, win=_i("WIN", 20))
    rho = G.rho_ref
    rn = F.node_rho(rho)
    lo, hi = G.in_y
    amps = [float(v) for v in os.environ.get("AMPS", "1+2+4+6+8+10+12+14+17+20+24+28+33+40").split("+")]
    res, k_lin = [], None
    xs = slice(G.s0 + 60, G.s0 + 60 + 100)                    # 1 um window starting 600 nm after the source
    for a in amps:
        t0 = time.time()
        d = inst.diag(rho, a)
        x1, x2, x3 = d["x"][1], d["x"][2], d["x"][3]
        D1 = inst.wd(x1, rho); D2 = inst.wd(x2, rho, 2); D3 = inst.wd(x3, rho, 3)
        P = float(D1[G.x_in:].sum())
        mat = rn >= 0.5
        stat = float((x1 - d["x_prev"])[:, mat].abs().pow(2).sum().sqrt() / x1[:, mat].abs().pow(2).sum().sqrt())
        Cx = torch.cat([x1[0][xs, lo:hi + 1], x1[1][xs, lo:hi + 1]], 1).cpu().numpy()
        z, amps_, rres = F.pencil(Cx, 2)
        kk = 1j * np.log(z) / F.DX[0]
        pw = (np.abs(amps_) ** 2).sum(1); j = int(np.argmax(pw))
        k = complex(kk[j])
        if k_lin is None:
            k_lin = k
        amp_lead = torch.sqrt(x1[0].abs() ** 2 + x1[1].abs() ** 2)[:, lo:hi + 1].amax(1)
        cone_src = float(amp_lead[G.s0 + 30:G.s0 + 80].max()); cone_in = float(amp_lead[G.x_in])
        mz_min = float(d["m"][2][:, lo:hi + 1][G.s0 + 20:G.x_in + 400].min())
        rec = {"a": a, "h_mT": a * F.H0 * MU0 * 1e3, "P_inc": P, "P_inc_W": inst.watts(P), "P_over_a2": P / a ** 2,
               "k": [k.real, k.imag], "dk_per_um_rad": (k.real - k_lin.real) * 1e-6, "lambda_nm": 2 * math.pi / k.real * 1e9,
               "pencil_resid": rres, "cone_rad_near_src": cone_src, "cone_rad_at_x_in": cone_in, "mz_min": mz_min,
               "harm2_frac": float(D2[G.x_in:].sum()) / P, "harm3_frac": float(D3[G.x_in:].sum()) / P,
               "window_change": stat, "t": time.time() - t0}
        res.append(rec)
        log(f"[calib] a {a:5.1f} (h {rec['h_mT']:.2f} mT): P_inc {P:.4e} ({rec['P_inc_W']*1e9:.3f} nW, P/a^2 {rec['P_over_a2']:.4e}) "
            f"k {k.real:.4e}{k.imag:+.2e}j lambda {rec['lambda_nm']:.0f} nm dphi/um {rec['dk_per_um_rad']:+.3f} rad | cone {cone_src:.3f} rad "
            f"(at x_in {cone_in:.3f}) mz_min {mz_min:.4f} | 2f {rec['harm2_frac']:.1e} 3f {rec['harm3_frac']:.1e} | window change {stat:.1e} "
            f"| {rec['t']:.0f}s")
        json.dump({"f0": F0, "cyc": cyc, "win": inst.win, "spp": inst.spp, "dtype": str(inst.dtype), "sweep": res},
                  open(os.path.join(outdir, "calib.json"), "w"), indent=1)


# ============================================================================================ campaign
class _NoSolver:
    t_setup = 0.0


class RouterCampaign(F.Campaign):
    """fdopt.Campaign with the FDFD physics replaced by the nonlinear time-domain instrument: channels L (drive A_LO) and
    H (drive A_HI) at the same f0. Objective per channel, averaged over the NWIN windows (settled performance only):
      sum_p w_p (T_p - target_p)^2  +  CW * softplus((C_TGT - C) / 1 dB) dB,  C = 10 log10(T_want / T_wrong)  (routing contrast).
    The run() / finalize() loop (phases, constraints, STE, legal polish, checkpoints) is fdopt's, unchanged."""

    def __init__(self, name, outdir):
        self.name, self.out = name, outdir
        os.makedirs(outdir, exist_ok=True)
        self.G = F.Geometry(name)
        self.D = F.Design(self.G)
        G = self.G
        log(f"[nlr:{name}] mesh {G.nx}x{G.ny} @ {F.DXNM:.0f} nm, design {G.c['SX']}x{G.c['SY']} cells at x[{G.dlo_x},{G.dhi_x}) "
            f"y[{G.dlo_y},{G.dhi_y}), in_y {G.in_y}, outs {G.out_y}, ports {G.port_reg}, x_in {G.x_in}, x_out {G.x_out}")
        self.inst = TDInst(G)
        self.amps = {"L": _f("A_LO", 3.0), "H": _f("A_HI", 30.0)}
        self.cw, self.ctgt = _f("CW", 0.004), _f("C_TGT", 13.0)
        self.S = _NoSolver()
        self.calibrate()
        json.dump({**G.summary(), "calib": self.calib, "td": {"cyc": self.inst.cyc, "win": self.inst.win, "windows": self.inst.windows(),
                   "ramp": self.inst.ramp, "spp": self.inst.spp, "dtype": str(self.inst.dtype), "amps": self.amps, "f0": F0,
                   "cw": self.cw, "c_tgt_dB": self.ctgt}},
                  open(os.path.join(outdir, "geom.json"), "w"), indent=1, default=str)
        for lab, fill in (("all-solid", 1.0), ("all-void", 0.0)):
            b = ((G.fixed_solid + G.design_mask * fill) >= 0.5).cpu().numpy()
            log(f"[nlr:{name}] fixed-geometry check ({lab} design): {self.D.viol(b)} sub-40nm cells")

    def calibrate(self):
        self.P_inc, self.calib, self.masks = {}, {}, {}
        for ch, a in self.amps.items():
            Ps = [float(self.inst.wd(x, self.G.rho_ref)[self.G.x_in:].sum()) for x in self.inst.phasors(self.G.rho_ref, a, grad=False)]
            P = Ps[-1]
            self.P_inc[ch] = P
            self.calib[ch] = {"a": a, "h_mT": a * F.H0 * MU0 * 1e3, "P_inc": P, "P_inc_W": self.inst.watts(P), "P_inc_windows": Ps, "f0": F0}
            log(f"[nlr:{self.name}] channel {ch}: drive {a:g} x H0 ({a*F.H0*MU0*1e3:.2f} mT), P_inc {P:.4e} ({self.inst.watts(P)*1e9:.3f} nW; "
                f"windows {[f'{v:.4e}' for v in Ps]})")

    def evaluate(self, rho, want_grad=True, tol=None, keep_fields=False):
        G = self.G
        grad = want_grad and torch.is_grad_enabled()
        J = 0.0
        res, fields, stats = {}, {}, {}
        for ch in G.c["channels"]:
            name = ch["name"]
            xs = self.inst.phasors(rho, self.amps[name], grad=grad)
            Jc, rs = 0.0, []
            for x in xs:
                r = F.readout(G, x, rho, self.P_inc[name])
                for p, (tgt, w) in ch["targets"].items():
                    Jc = Jc + w * (r["T"][p] - tgt) ** 2
                pw, px = WANT[name]
                C = 10 * torch.log10(r["T"][pw].clamp(min=1e-9) / r["T"][px].clamp(min=1e-9))
                Jc = Jc + self.cw * torch.nn.functional.softplus(self.ctgt - C)
                rs.append(r)
            J = J + Jc / len(xs)
            r = rs[-1]
            pw, px = WANT[name]
            res[name] = {"T": {p: float(v.detach()) for p, v in r["T"].items()}, "R": float(r["R"].detach()),
                         "loss": float(r["loss"].detach()),
                         "contrast_dB": 10 * math.log10(max(float(r["T"][pw].detach()), 1e-12) / max(float(r["T"][px].detach()), 1e-12)),
                         "T_prev_window": {p: float(v.detach()) for p, v in rs[0]["T"].items()}}
            if keep_fields:
                fields[name] = xs[-1].detach().cpu().numpy().astype(np.complex64)
        return J, res, stats, fields


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "calib":
        calib(out)
    elif cmd == "run":
        C = RouterCampaign(os.environ.get("NLR_DEVICE", "router"), out)
        C.run()
