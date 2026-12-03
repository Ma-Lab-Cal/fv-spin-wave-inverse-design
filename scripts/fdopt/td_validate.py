"""Time-domain validation of the FDFD-optimised designs.

Ground truth = NeuralMag's nonlinear LLG integrated in time (torchdiffeq dopri5, rtol = atol = TOL) on the SAME mesh,
material, absorbers, design and drive masks as the FDFD optimisation (scripts/fdopt/fdopt.py). The drive starts at t = 0
from the relaxed state; 10-cycle lock-in blocks (8 samples per period, integer periods) give the e^{+iwt} phasor of
(m_x, m_y), directly comparable with the FDFD solution.

Per (device, channel):
  1. FDFD: masks, incident power and the final-design solution recomputed here (tol 1e-10), i.e. exactly the optimiser's
     problem;
  2. time domain, straight-lead reference with the same source (REF_CYCLES)  -> P_inc(TD);
  3. time domain, final design (CYCLES)                                        -> block phasors.
Time-domain error sources are tracked separately so a disagreement can be attributed:
  * ring-up: block-to-block change, relative L2 to FDFD per block, and a vector Aitken (one slow mode) extrapolation of the
    block sequence to t -> inf (lambda = block-to-block contraction; e-fold time reported);
  * nonlinearity (finite drive): H0S scales the drive (the FDFD answer is the linear limit; TD phasors are divided by H0S);
  * integrator tolerance: TOL.
Readouts (identical to the optimiser): T_p = D_p / P_inc, R = 1 - D_in / P_inc, with P_inc from the TD reference (TD
self-consistent) and, for comparison, from the FDFD reference.
Resume-safe (checkpoint every CKPT blocks to the output directory).
Usage: python td_validate.py <device> <channel> <final_rho.npy> <outdir>
Env: CYCLES (960) REF_CYCLES (200) TOL (1e-7) H0S (1.0) BLOCK (10) SPC (8) CKPT (10) BENCH (0)
     TD_WINS (averaging windows over the last N cycles, "100,200") REF_WIN (reference average, 100 cycles)
2026-10-25: readout over G.port_reg (= fdopt.readout; three-face devices), 200-cycle runs use TD_WINS "20,100" REF_WIN 20."""
import os, sys, json, math, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("KEEP_REF", "1")
import fdopt as F
import neuralmag as nm
if os.environ.get("TD_IMPORT"):                 # register extra devices (e.g. TD_IMPORT=nlr_router -> "router")
    import importlib
    importlib.import_module(os.environ["TD_IMPORT"])

_f = lambda n, d: float(os.environ.get(n, d)); _i = lambda n, d: int(os.environ.get(n, d))


def log(*a):
    print(*a, flush=True)


COMMIT = None          # set by the Modal wrapper (volume commit after every checkpoint)


class TDRun:
    """Streaming lock-in integration with checkpoints."""

    def __init__(self, name, rho, alpha, mc, ms, f0, outdir, tol, block, spc):
        self.name, self.f0, self.w = name, f0, 2 * math.pi * f0
        self.st = F.make_state(rho)
        st = self.st
        st.material.alpha = nm.Function(st, shape=(1,), tensor=alpha)
        mc_, ms_, w = mc, ms, self.w
        nm.ExternalField(lambda t: mc_ * torch.cos(w * t) + ms_ * torch.sin(w * t)).register(st, "drive")
        nm.TotalField("exchange", "demag", "bias", "drive").register(st)
        self.llg = nm.LLGSolver(st, rtol=tol, atol=tol)
        self.block, self.spc = block, spc
        self.ck = os.path.join(outdir, f"td_ckpt_{name}.pt")

    def run(self, cycles, on_block, ckpt_every=10):
        st, T0 = self.st, 1.0 / self.f0
        nblk = int(round(cycles / self.block)); n = self.block * self.spc
        kb0, state = 0, None
        if os.path.exists(self.ck):
            c = torch.load(self.ck, map_location=F.DEV, weights_only=False)
            st.m.tensor[:] = c["m"]; kb0 = c["kb"]; state = c["state"]
            log(f"[td:{self.name}] resume at block {kb0}")
        t0 = time.time()
        for kb in range(kb0, nblk):
            j = torch.arange(n + 1, dtype=torch.float64, device=F.DEV)
            times = (kb * self.block + j / self.spc) * T0
            with torch.no_grad():
                tr = self.llg.solve(times)
            st.m.tensor[:] = tr[-1]
            seg = tr[:n, ..., :2].to(torch.complex128)
            e = torch.exp(-1j * self.w * times[:n])
            P = (2.0 / n) * (seg * e[:, None, None, None]).sum(0)          # (nx+1, ny+1, 2) e^{+iwt} phasor
            del tr, seg
            state = on_block(kb, P.permute(2, 0, 1).contiguous(), state)  # -> (2, nx+1, ny+1) like FDFD x
            if (kb + 1) % ckpt_every == 0 or kb == nblk - 1:
                torch.save({"m": st.m.tensor.detach().clone(), "kb": kb + 1, "state": state}, self.ck + ".tmp")
                os.replace(self.ck + ".tmp", self.ck)
                if COMMIT is not None:
                    COMMIT()
                el = time.time() - t0
                log(f"[td:{self.name}] {(kb+1)*self.block}/{cycles} cycles, {el:.0f} s this session "
                    f"({el/max(1,(kb+1-kb0)*self.block):.2f} s/cycle)")
        return state


def main(argv=None):
    dev, ch, rho_path, out = (argv or sys.argv[1:])[:4]
    os.makedirs(out, exist_ok=True)
    CYC, RCYC, TOL, H0S = _i("CYCLES", 960), _i("REF_CYCLES", 200), _f("TOL", 1e-7), _f("H0S", 1.0)
    BLK, SPC, CKE, BENCH = _i("BLOCK", 10), _i("SPC", 8), _i("CKPT", 10), _i("BENCH", 0)
    tag = f"{dev}_{ch}_h{H0S:g}_tol{TOL:g}"
    if _i("TD_ONLY_CH", 0):     # FDFD set-up for the validated channel only (triway3f350sym: 3 frequencies do not fit an A100-80GB)
        F.DEVICES[dev]["channels"] = [c for c in F.DEVICES[dev]["channels"] if c["name"] == ch]
    C = F.Campaign(dev, os.path.join(out, "_fdfd"))
    G = C.G
    chd = [c for c in G.c["channels"] if c["name"] == ch][0]
    f0 = chd["f0"]
    mc, ms = C.masks[ch]
    rho = torch.tensor(np.load(rho_path), dtype=torch.float64, device=F.DEV)
    rho = torch.where(rho >= 0.5, torch.ones_like(rho), torch.full_like(rho, F.EPS))
    with torch.no_grad():
        _, res_fd, st_fd, fields = C.evaluate(rho, tol=1e-10, keep_fields=True)
    x_fd = torch.tensor(fields[ch], dtype=torch.complex128, device=F.DEV)
    xr_fd = torch.tensor(C.ref_x[ch], dtype=torch.complex128, device=F.DEV)
    P_fd = C.P_inc[ch]
    C.S.release(); del C.S
    torch.cuda.empty_cache()
    al = G.alpha
    rn = F.node_rho(rho); rn_ref = F.node_rho(G.rho_ref)
    mat = rn >= 0.5; mat_ref = rn_ref >= 0.5
    log(f"[{tag}] FDFD: {res_fd[ch]}  (P_inc {P_fd:.5e}, it {st_fd[ch].get('fwd_iters')}, resid {st_fd[ch].get('fwd_resid'):.1e})")

    def readout(x, P, rn_):
        WD = al * rn_ * (x[0].abs() ** 2 + x[1].abs() ** 2)
        D_in = float(WD[G.x_in:].sum())
        T = {p: float(WD[r].sum()) / P for p, r in G.port_reg.items()}
        return {"T": T, "R": 1 - D_in / P, "loss": D_in / P - sum(T.values())}

    def rel(a, b, m):
        d = (a - b)[:, m]; r = b[:, m]
        return float(d.abs().pow(2).sum().sqrt() / r.abs().pow(2).sum().sqrt())

    def cplx_ratio(a, b, m):       # <b, a>/<b, b>: amplitude ratio and phase of TD relative to FDFD
        aa, bb = a[:, m], b[:, m]
        c = (bb.conj() * aa).sum() / (bb.abs() ** 2).sum()
        return [float(c.abs()), float(torch.angle(c))]

    # ------------------------------------------------------------------ TD reference (straight lead, same source)
    if BENCH:
        RCYC = 0
    ref_hist = []

    def on_ref(kb, P, state):
        x = P / H0S
        st_ = state or {"buf": [], "hist": []}
        WD = al * rn_ref * (x[0].abs() ** 2 + x[1].abs() ** 2)
        Pin = float(WD[G.x_in:].sum())
        st_["hist"].append({"cycles": (kb + 1) * BLK, "P_inc": Pin, "rel_fd": rel(x, xr_fd, mat_ref)})
        st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-20:]
        return st_

    P_td = None
    if RCYC > 0:
        R = TDRun("ref_" + tag, G.rho_ref, al[..., None], mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
        sref = R.run(RCYC, on_ref, CKE)
        ref_hist[:] = sref["hist"]
        xr_td = torch.stack(sref["buf"][-(_i("REF_WIN", 100) // BLK):]).mean(0).to(F.DEV).to(torch.complex128)
        WD = al * rn_ref * (xr_td[0].abs() ** 2 + xr_td[1].abs() ** 2)
        P_td = float(WD[G.x_in:].sum())
        log(f"[{tag}] TD reference: P_inc {P_td:.5e} (FDFD {P_fd:.5e}, ratio {P_td/P_fd:.5f}); field rel L2 vs FDFD "
            f"{rel(xr_td, xr_fd, mat_ref):.2e}; last-block change {ref_hist[-1]['rel_fd']:.2e}")
        del R
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------ TD device
    hist = []

    def on_dev(kb, P, state):
        x = P / H0S
        st_ = state or {"buf": [], "hist": []}
        prev = st_["buf"][-1].to(F.DEV).to(torch.complex128) if st_["buf"] else None
        rec = {"cycles": (kb + 1) * BLK, "rel_fd": rel(x, x_fd, mat),
               "rel_prev": rel(x, prev, mat) if prev is not None else None,
               "ro_fdP": readout(x, P_fd, rn)}
        if P_td:
            rec["ro_tdP"] = readout(x, P_td, rn)
        st_["hist"].append(rec)
        st_["buf"] = (st_["buf"] + [x.to(torch.complex64).cpu()])[-30:]
        if BENCH or kb % 5 == 4:
            log(f"   [{tag}] {rec['cycles']:5d} cyc: rel L2 vs FDFD {rec['rel_fd']:.3e}  block change {rec['rel_prev'] or 0:.2e}  "
                + " ".join(f"T_{p} {v:.4f}" for p, v in rec['ro_fdP']['T'].items()) + f" R {rec['ro_fdP']['R']:.4f}")
        return st_

    t0 = time.time()
    D = TDRun("dev_" + tag, rho, al[..., None], mc * H0S, ms * H0S, f0, out, TOL, BLK, SPC)
    sdev = D.run(BENCH if BENCH else CYC, on_dev, CKE)
    wall = time.time() - t0
    hist = sdev["hist"]
    if BENCH:
        log(f"[{tag}] BENCH {BENCH} cycles: {wall:.1f} s -> {wall/BENCH:.2f} s/cycle (mesh {G.nx}x{G.ny})")
        json.dump({"tag": tag, "s_per_cycle": wall / BENCH, "nx": G.nx, "ny": G.ny}, open(os.path.join(out, f"bench_{tag}.json"), "w"))
        return
    buf = [b.to(F.DEV).to(torch.complex128) for b in sdev["buf"]]
    win = {}
    for lab, nb in ((f"last{w}", int(w) // BLK) for w in os.environ.get("TD_WINS", "100,200").split(",")):
        if len(buf) >= nb:
            xw = torch.stack(buf[-nb:]).mean(0)
            win[lab] = {"rel_fd": rel(xw, x_fd, mat), "ratio": cplx_ratio(xw, x_fd, mat), "ro_fdP": readout(xw, P_fd, rn),
                        "ro_tdP": readout(xw, P_td, rn) if P_td else None}
    # vector Aitken extrapolation with one slow mode: Delta_b = x_{b+1} - x_b ~ lambda^b v
    lam = []
    for b in range(len(buf) - 6, len(buf) - 1):
        d1 = (buf[b + 1] - buf[b])[:, mat]; d0 = (buf[b] - buf[b - 1])[:, mat]
        lam.append(complex((d0.conj() * d1).sum() / (d0.abs() ** 2).sum()))
    lam_m = complex(np.median([l.real for l in lam]), np.median([l.imag for l in lam]))
    extr = None
    lam_spread = float(np.std([abs(l) for l in lam]))
    if not (0.3 < abs(lam_m) < 0.999 and lam_spread < 0.03):
        log(f"[{tag}] extrapolation skipped: lambda {abs(lam_m):.3f} spread {lam_spread:.3f} (not a single slow mode)")
        lam_m = 0.0
    if 0.3 < abs(lam_m) < 0.999:
        x_inf = buf[-1] + (buf[-1] - buf[-2]) * (lam_m / (1 - lam_m))
        extr = {"lambda": [lam_m.real, lam_m.imag], "lambda_abs": abs(lam_m), "efold_cycles": -BLK / math.log(abs(lam_m)) if abs(lam_m) > 0 else 0,
                "lambda_spread": float(np.std([abs(l) for l in lam])), "rel_fd": rel(x_inf, x_fd, mat),
                "ratio": cplx_ratio(x_inf, x_fd, mat), "ro_fdP": readout(x_inf, P_fd, rn), "ro_tdP": readout(x_inf, P_td, rn) if P_td else None}
        np.save(os.path.join(out, f"x_extrap_{tag}.npy"), x_inf.cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"x_td_last100_{tag}.npy"), torch.stack(buf[-10:]).mean(0).cpu().numpy().astype(np.complex64))
    np.save(os.path.join(out, f"x_fd_{tag}.npy"), x_fd.cpu().numpy().astype(np.complex64))
    resj = {"tag": tag, "device": dev, "channel": ch, "f0": f0, "cycles": CYC, "ref_cycles": RCYC, "tol": TOL, "h0_scale": H0S,
            "block": BLK, "spc": SPC, "nx": G.nx, "ny": G.ny, "wall_dev_s": wall,
            "fdfd": {"res": res_fd[ch], "P_inc": P_fd, "iters": st_fd[ch].get("fwd_iters"), "resid": st_fd[ch].get("fwd_resid")},
            "td_ref": {"P_inc": P_td, "hist": ref_hist}, "hist": hist, "windows": win, "extrapolated": extr}
    json.dump(resj, open(os.path.join(out, f"td_{tag}.json"), "w"), indent=1)
    if COMMIT is not None:
        COMMIT()
    log(f"[{tag}] DONE: FDFD {res_fd[ch]}")
    for k, v in win.items():
        log(f"   window {k}: rel L2 {v['rel_fd']:.3e} ratio {v['ratio']}  TD-P {v['ro_tdP']}  FD-P {v['ro_fdP']}")
    if extr:
        log(f"   extrapolated (lambda {abs(lam_m):.4f}, e-fold {extr['efold_cycles']:.0f} cyc): rel L2 {extr['rel_fd']:.3e}  TD-P {extr['ro_tdP']}")


if __name__ == "__main__":
    main()
