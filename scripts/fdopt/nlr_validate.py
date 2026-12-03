"""Validation of a nonlinear power-router design (scripts/fdopt/nlr_router.py), all with the full nonlinear LLG unless stated.
Parts (argv[3], "+"-separated; default all):
  sweep    steady-state power sweep: T_A, T_B, R, loss, routing contrast, harmonic content at the ports (2f, 3f), stationarity
           (two consecutive windows), peak cone angle in the design region -- vs drive level a (P_inc(a) from the straight lead)
  linear   linearised LLG: (i) FDFD at f0 (exact linear limit), (ii) the linearised LLG integrated in time (tdllg.LinLLG) at the low
           and the high drive level -> the routing must be power-independent there (the switching is a nonlinear effect)
  step     power steps L -> H -> L (raised-cosine 2-cycle transitions): per-period envelopes at the input plane and both port
           planes; switching times (90 % of the way to the new steady level, measured from the input envelope's midpoint crossing)
  burst    finite bursts at the low and high level (durations BURSTS ns): delivered ENERGY per port by calorimetry over the whole
           run (alpha rho |dm/dt|^2 beyond each port plane, all frequencies) / straight-lead burst energy past x_in; envelopes
  spectrum CW at both levels: m_x time series at the port-plane centres over the last 64 periods -> spectra (harmonics, sidebands)
Usage: python nlr_validate.py <final_rho.npy> <outdir> [parts]   env A_LO A_HI CYC_V (200) AMPS BURSTS ("10+30")
Outputs: <outdir>/validate.json (+ npz with envelopes / spectra / fields)."""
import os, sys, json, math, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fdopt as F
import nlr_router as R
from nmag import tdllg as T

_f, _i, log = F._f, F._i, F.log


def load_rho(path, G):
    r = torch.tensor(np.load(path), dtype=torch.float64, device=F.DEV)
    return torch.where(r >= 0.5, 1.0, F.EPS)


def main(argv=None):
    argv = argv or sys.argv[1:]
    rho_path, out = argv[0], argv[1]
    parts = (argv[2] if len(argv) > 2 else "sweep+linear+step+burst+spectrum").split("+")
    os.makedirs(out, exist_ok=True)
    DEVN = os.environ.get("NLR_DEVICE", "router")                # router350: the 2026-10-20 redesign (350 nm leads)
    G = F.Geometry(DEVN)
    rho = load_rho(rho_path, G)
    aL, aH = _f("A_LO", 3.0), _f("A_HI", 30.0)
    cyc = _i("CYC_V", 200)
    inst = R.TDInst(G, cyc=cyc, win=20)
    rn = F.node_rho(rho)
    jpath = os.path.join(out, "validate.json")
    V = json.load(open(jpath)) if os.path.exists(jpath) else {}
    V.update({"rho": rho_path, "a_lo": aL, "a_hi": aH, "cyc": cyc, "spp": inst.spp, "f0": R.F0, "dtype": str(inst.dtype)})
    save = lambda: json.dump(V, open(jpath, "w"), indent=1, default=float)
    Pcache = {}

    def P_inc(a):
        if a not in Pcache:
            x = inst.phasor(G.rho_ref, a, grad=False)
            Pcache[a] = float(inst.wd(x, G.rho_ref)[G.x_in:].sum())
        return Pcache[a]

    def ports_ro(x, P, h=1):
        W = inst.wd(x, rho, h)
        return {p: float(W[r].sum()) / P for p, r in G.port_reg.items()}, float(W[G.x_in:].sum()) / P

    # ------------------------------------------------------------------ steady-state power sweep
    if "sweep" in parts:
        amps = [float(v) for v in os.environ.get("AMPS", "1+2+3+5+7+10+13+16+19+22+25+28+30+32+34+37+40").split("+")]
        sw = []
        dmask = G.design_mask >= 0.5
        for a in amps:
            t0 = time.time()
            P = P_inc(a)
            d = inst.diag(rho, a)
            x1 = d["x"][1]
            T1, Din = ports_ro(x1, P)
            T2, _ = ports_ro(d["x"][2], P, 2); T3, _ = ports_ro(d["x"][3], P, 3)
            Tprev, _ = ports_ro(d["x_prev"], P)
            mat = rn >= 0.5
            stat = float((x1 - d["x_prev"])[:, mat].abs().pow(2).sum().sqrt() / x1[:, mat].abs().pow(2).sum().sqrt())
            amp = torch.sqrt(x1[0].abs() ** 2 + x1[1].abs() ** 2)
            dn = torch.nn.functional.pad(dmask.double(), (0, 1, 0, 1)) > 0
            cone = float((amp * (rn >= 0.5))[dn].max())
            rec = {"a": a, "h_mT": a * F.H0 * R.MU0 * 1e3, "P_inc": P, "P_inc_nW": inst.watts(P) * 1e9, "T": T1, "T_prev_window": Tprev,
                   "R": 1 - Din, "loss": Din - sum(T1.values()), "T_2f": T2, "T_3f": T3,
                   "contrast_A_over_B_dB": 10 * math.log10(max(T1["A"], 1e-12) / max(T1["B"], 1e-12)),
                   "window_change": stat, "cone_max_design_rad": cone, "mz_min": float(d["m"][2][mat].min())}
            sw.append(rec)
            log(f"[sweep] a {a:5.1f} ({rec['P_inc_nW']:.3f} nW): T_A {T1['A']:.4f} T_B {T1['B']:.4f} R {rec['R']:.4f} loss {rec['loss']:.4f} "
                f"| A/B {rec['contrast_A_over_B_dB']:+.1f} dB | 2f {sum(T2.values()):.1e} 3f {sum(T3.values()):.1e} | window change {stat:.1e} "
                f"| cone max {cone:.3f} rad | {time.time()-t0:.0f}s")
            V["sweep"] = sw; save()

    # ------------------------------------------------------------------ linearised LLG
    if "linear" in parts:
        lin = {}
        # (i) FDFD at f0
        st = F.make_state(G.rho_ref)
        F.DEVICES["router_fd"] = {**F.DEVICES[DEVN], "channels": [dict(name="lin", f0=R.F0, drive="even", targets={})]}
        Gf = F.Geometry("router_fd")
        S = F.Solver(Gf, st)
        S.setup(Gf.rho_ref)
        mc, ms = F.line_masks(Gf, 1)
        with torch.no_grad():
            xr = S.solve(Gf.rho_ref, R.F0, mc, ms, key="ref", tol=1e-10)
            Pf = float((Gf.alpha * F.node_rho(Gf.rho_ref) * (xr[0].abs() ** 2 + xr[1].abs() ** 2))[Gf.x_in:].sum())
        S.setup(rho)
        with torch.no_grad():
            xd = S.solve(rho, R.F0, mc, ms, key="dev", tol=1e-10)
        r = F.readout(Gf, xd, rho, Pf)
        lin["fdfd"] = {"T": {p: float(v) for p, v in r["T"].items()}, "R": float(r["R"]), "loss": float(r["loss"]), "P_inc": Pf}
        np.save(os.path.join(out, "x_fdfd.npy"), xd.cpu().numpy().astype(np.complex64))
        S.release(); del S
        log(f"[linear] FDFD (linear limit): {lin['fdfd']}")
        # (ii) linearised LLG in time at both drive levels
        for lab, a in (("lo", aL), ("hi", aH)):
            res = {}
            for nm_, rr in (("ref", G.rho_ref), ("dev", rho)):
                L = T.LinLLG(st, G.alpha, F.BIAS, mc, ms, R.F0, rr, inst.spp)
                lk = T.LockIn(L, (cyc - 20) * inst.spp, cyc * inst.spp)
                ph = T.run_forward(L, None, cyc * inst.spp, inst.env(a), lk, m0=L.zeros())["phasor"][1]
                res[nm_] = torch.complex(ph[0], ph[1])
            Pl = float(inst.wd(res["ref"], G.rho_ref)[G.x_in:].sum())
            Tl, Dl = ports_ro(res["dev"], Pl)
            lin[f"td_linear_{lab}"] = {"a": a, "T": Tl, "R": 1 - Dl, "loss": Dl - sum(Tl.values()), "P_inc": Pl, "P_inc_over_a2": Pl / a ** 2}
            log(f"[linear] linearised-LLG TD at a {a:g}: T {Tl} R {1-Dl:.4f} (P_inc/a^2 {Pl/a**2:.4e})")
        V["linear"] = lin; save()

    # ------------------------------------------------------------------ helpers for time-resolved runs
    lo, hi = G.in_y
    mon = {"in": (G.x_in, slice(lo, hi + 1))}
    for p, (y0, y1) in G.out_y.items():
        mon[p] = (G.x_out, slice(y0, y1 + 1))
    spp, Tp = inst.spp, inst.Tp

    class Env:
        """per-period lock-in envelope at the monitor lines (sum over the line of |x|^2) + calorimetric energy per region."""

        def __init__(self, rho_, energy=False):
            self.cur = {k: 0 for k in mon}
            self.env = {k: [] for k in mon}
            self.rho_ = rho_
            self.energy = energy
            self.prev = None
            self.E = {"in": 0.0, **{p: 0.0 for p in G.port_reg}}
            self.Wd = G.alpha * F.node_rho(rho_)

        def __call__(self, k, m):
            t = k * inst.sys.dt
            ph = complex(math.cos(inst.sys.w * t), -math.sin(inst.sys.w * t))
            for key, (xi, sl) in mon.items():
                v = m[:2, xi, sl].to(torch.float64)
                self.cur[key] = self.cur[key] + v * ph if not isinstance(self.cur[key], int) else v.to(torch.complex128) * ph
            if k % spp == 0:
                for key in mon:
                    z = (2.0 / spp) * self.cur[key]
                    self.env[key].append(float((z.abs() ** 2).sum()))
                    self.cur[key] = 0
            if self.energy:
                if self.prev is not None:
                    dm = (m - self.prev) / inst.sys.dt
                    D = self.Wd * (dm * dm).sum(0).to(torch.float64) / (2 * math.pi * inst.f0) ** 2 * 2   # same units as wd(): |dm/dt|^2 = w^2 |x|^2 / 2
                    self.E["in"] += float(D[G.x_in:].sum()) * inst.sys.dt
                    for p, r_ in G.port_reg.items():
                        self.E[p] += float(D[r_].sum()) * inst.sys.dt
                self.prev = m.clone()

    def crossing(y, level, start, rising=True):
        for i in range(start, len(y)):
            if (y[i] >= level) if rising else (y[i] <= level):
                return i
        return None

    # ------------------------------------------------------------------ power steps L -> H -> L
    if "step" in parts:
        t1, t2, t3 = _i("STEP_T1", 150), _i("STEP_T2", 300), _i("STEP_T3", 450)
        tr = 2 * Tp
        ramp = inst.ramp * Tp

        def env_step(t):
            if t < ramp:
                return aL * 0.5 * (1 - math.cos(math.pi * t / ramp))
            def blend(t, ts, a0, a1):
                if t <= ts * Tp:
                    return a0
                if t >= ts * Tp + tr:
                    return a1
                return a0 + (a1 - a0) * 0.5 * (1 - math.cos(math.pi * (t - ts * Tp) / tr))
            return blend(t, t1, aL, aH) if t < t2 * Tp else blend(t, t2, aH, aL)
        E = Env(rho)
        T.run_forward(inst.sys, rho.to(inst.dtype), t3 * spp, env_step, None, on_step=E)
        env = {k: np.array(v) for k, v in E.env.items()}
        np.savez_compressed(os.path.join(out, "step_envelopes.npz"), **env, t1=t1, t2=t2, t3=t3, Tp=Tp)
        sw = {}
        for (ts, te, up) in ((t1, t2, True), (t2, t3, False)):
            lvl0 = {k: float(np.mean(v[ts - 20:ts])) for k, v in env.items()}
            lvl1 = {k: float(np.mean(v[te - 20:te])) for k, v in env.items()}
            mid_in = 0.5 * (lvl0["in"] + lvl1["in"])
            i_in = crossing(env["in"], mid_in, ts, rising=up)
            rec = {"from_level": lvl0, "to_level": lvl1, "input_mid_cross_period": i_in}
            for p in G.out_y:
                rising = lvl1[p] > lvl0[p]
                l90 = lvl0[p] + 0.9 * (lvl1[p] - lvl0[p]); l10 = lvl0[p] + 0.1 * (lvl1[p] - lvl0[p])
                i90 = crossing(env[p], l90, ts, rising); i10 = crossing(env[p], l10, ts, rising)
                # settled: stays within 10 % of the step from the new level afterwards
                tol = 0.1 * abs(lvl1[p] - lvl0[p]); seg = env[p][ts:te]
                bad = [i for i in range(len(seg)) if abs(seg[i] - lvl1[p]) > tol]
                i_set = ts + (bad[-1] + 1 if bad else 0)
                rec[p] = {"t90_ns": None if (i90 is None or i_in is None) else (i90 - i_in) * Tp * 1e9,
                          "t10_90_ns": None if (i90 is None or i10 is None) else (i90 - i10) * Tp * 1e9,
                          "settle10_ns": None if i_in is None else (i_set - i_in) * Tp * 1e9}
            sw["L_to_H" if up else "H_to_L"] = rec
            log(f"[step] {'L->H' if up else 'H->L'}: " + " | ".join(f"{p}: 90% after {rec[p]['t90_ns']} ns, 10-90 {rec[p]['t10_90_ns']} ns, settled(10%) {rec[p]['settle10_ns']} ns" for p in G.out_y))
        V["step"] = {"t1": t1, "t2": t2, "t3": t3, "switch": sw}; save()

    # ------------------------------------------------------------------ bursts
    if "burst" in parts:
        bres = []
        for dur_ns in [float(v) for v in os.environ.get("BURSTS", "10+30").split("+")]:
            for lab, a in (("lo", aL), ("hi", aH)):
                t_on, t_off = 2 * Tp, 2 * Tp + dur_ns * 1e-9
                envb = inst.env(a, burst=(t_on, t_off, 2 * Tp))
                n_per = int(math.ceil((t_off + 2 * Tp) / Tp)) + _i("BURST_TAIL", 90)
                Es, Ed = Env(G.rho_ref, energy=True), Env(rho, energy=True)
                T.run_forward(inst.sys, G.rho_ref.to(inst.dtype), n_per * spp, envb, None, on_step=Es)
                T.run_forward(inst.sys, rho.to(inst.dtype), n_per * spp, envb, None, on_step=Ed)
                Ein = Es.E["in"]
                rec = {"dur_ns": dur_ns, "level": lab, "a": a, "periods": n_per, "E_inc": Ein,
                       "T_energy": {p: Ed.E[p] / Ein for p in G.port_reg}, "R_energy": 1 - Ed.E["in"] / Ein,
                       "tail_check_last_period_env": {k: v[-1] / max(v) if max(v) > 0 else 0 for k, v in Ed.env.items()}}
                rec["contrast_dB"] = 10 * math.log10(max(rec["T_energy"]["A"], 1e-12) / max(rec["T_energy"]["B"], 1e-12))
                bres.append(rec)
                np.savez_compressed(os.path.join(out, f"burst_{dur_ns:g}ns_{lab}.npz"), **{k: np.array(v) for k, v in Ed.env.items()},
                                    **{f"ref_{k}": np.array(v) for k, v in Es.env.items()}, Tp=Tp, t_on=t_on, t_off=t_off)
                log(f"[burst] {dur_ns:g} ns at a {a:g}: energy T_A {rec['T_energy']['A']:.4f} T_B {rec['T_energy']['B']:.4f} R {rec['R_energy']:.4f} "
                    f"A/B {rec['contrast_dB']:+.1f} dB")
                V["burst"] = bres; save()

    # ------------------------------------------------------------------ spectra and steady-state fields
    if "spectrum" in parts:
        spec = {}
        nrec = 64 * spp
        for lab, a in (("lo", aL), ("hi", aH)):
            traces = {p: [] for p in G.out_y}
            cx = {p: (G.x_out, (y0 + y1) // 2) for p, (y0, y1) in G.out_y.items()}
            k0 = cyc * spp - nrec

            def rec_(k, m):
                if k > k0:
                    for p, (xi, yi) in cx.items():
                        traces[p].append(float(m[0, xi, yi]))
            lk = inst.lock(cyc - 20, cyc, (1, 2, 3))
            r = T.run_forward(inst.sys, rho.to(inst.dtype), cyc * spp, inst.env(a), lk, on_step=rec_)
            x1 = torch.complex(r["phasor"][1][0].double(), r["phasor"][1][1].double())
            np.save(os.path.join(out, f"x_{lab}.npy"), x1.cpu().numpy().astype(np.complex64))
            fr = np.fft.rfftfreq(nrec, inst.sys.dt)
            S_ = {}
            for p, tr_ in traces.items():
                y = np.array(tr_) - np.mean(tr_)
                Y = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
                S_[p] = Y
                h = {f"{n}f": float(Y[np.argmin(abs(fr - n * R.F0))] / Y[np.argmin(abs(fr - R.F0))]) for n in (2, 3, 4)}
                spec.setdefault(lab, {})[p] = h
            np.savez_compressed(os.path.join(out, f"spectrum_{lab}.npz"), f=fr, **S_)
            log(f"[spectrum] a {a:g}: port-centre harmonic power ratios {spec[lab]}")
        V["spectrum"] = spec; save()
    log("NLR_VALIDATE_DONE")


if __name__ == "__main__":
    main()
