"""Spectral response of a nonlinear power-router design with the full nonlinear LLG in time (the linear devices use the FDFD spectrum.py). Same instrument as nlr_validate's sweep (CYC_V
cycles, default 200, lock-in over the last 20, raised-cosine ramp), at fixed INCIDENT spin-wave power: at every frequency the
drive amplitude is calibrated on the straight lead so that the carrier power past x_in equals P_LO_NW / P_HI_NW (defaults =
the design levels 0.026 / 2.471 nW at 2.7 GHz); the device is then run at that drive and normalised by the measured
straight-lead power at that drive. Per point: T_A, T_B, R, loss, contrast, 3f content, stationarity (relative change between
the last two 20-cycle windows; > 0.02 = not steady), drive amplitude, straight-lead stationarity.
Usage: python nlr_spectrum.py <final_rho.npy> <out.json>   env FREQS ('a:b:d+...' GHz, as spectrum.py), CYC_V, P_LO_NW,
P_HI_NW, NLR_DEVICE/NLR_SX/NLR_PAD/... as the run. Resume-safe (JSON written after every frequency)."""
import gc, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fdopt as F
import nlr_router as R
from spectrum import grid
from nlr_validate import load_rho

_f, _i, log = F._f, F._i, F.log


def main(rho_path, out):
    G = F.Geometry(os.environ.get("NLR_DEVICE", "router350"))
    rho = load_rho(rho_path, G)
    rn = F.node_rho(rho)
    cyc = _i("CYC_V", 200)
    levels = {"L": _f("P_LO_NW", 0.026), "H": _f("P_HI_NW", 2.471)}
    a_guess = {"L": _f("A_LO", 2.8), "H": _f("A_HI", 28.0)}
    res = json.load(open(out)) if os.path.exists(out) else {}
    fs = grid(os.environ.get("FREQS", "2.40:3.00:0.02"))
    if os.environ.get("ORDER", "coarse") == "coarse":          # every other point first, so a coarse spectrum exists early
        fs = fs[::2] + fs[1::2]
    for f in fs:
        key = f"{f:.4f}"
        if key in res:
            continue
        t0 = time.time()
        inst = R.TDInst(G, f0=f * 1e9, cyc=cyc, win=20)
        Wper = inst.watts(1.0) * 1e9                             # nW per unit of sum(alpha rho |x|^2)

        def straight(a):
            d = inst.diag(G.rho_ref, a, hs=(1,))
            x, xp = d["x"][1], d["x_prev"]
            D = float(inst.wd(x, G.rho_ref)[G.x_in:].sum())
            Dp = float(inst.wd(xp, G.rho_ref)[G.x_in:].sum())
            return D, abs(D - Dp) / D

        rec = {"f_GHz": f, "spp": inst.spp, "cyc": cyc}
        for lev, Pt in levels.items():
            Dt = Pt / Wper
            a, (D, ch) = a_guess[lev], straight(a_guess[lev])
            pts = [(a, D, ch)]
            for it in range(5):                                   # secant on log D vs log a (slope 2 in the linear regime)
                if abs(D / Dt - 1) < 0.005:
                    break
                if len(pts) >= 2 and abs(math.log(pts[-1][0] / pts[-2][0])) > 1e-6:
                    s = math.log(pts[-1][1] / pts[-2][1]) / math.log(pts[-1][0] / pts[-2][0])
                    s = min(max(s, 0.5), 4.0)
                else:
                    s = 2.0
                a = a * (Dt / D) ** (1.0 / s)
                D, ch = straight(a)
                pts.append((a, D, ch))
            d = inst.diag(rho, a, hs=(1, 3))
            x1, xp = d["x"][1], d["x_prev"]
            W1 = inst.wd(x1, rho)
            T = {p: float(W1[r].sum()) / D for p, r in G.port_reg.items()}
            Din = float(W1[G.x_in:].sum()) / D
            W3 = inst.wd(d["x"][3], rho, 3)
            T3 = sum(float(W3[r].sum()) / D for r in G.port_reg.values())
            mat = rn >= 0.5
            stat = float((x1 - xp)[:, mat].abs().pow(2).sum().sqrt() / x1[:, mat].abs().pow(2).sum().sqrt())
            want, wrong = ("A", "B") if lev == "L" else ("B", "A")
            rec[lev] = {"a": a, "P_inc": D, "P_inc_nW": D * Wper, "P_target_nW": Pt, "calib": pts, "lead_window_change": ch,
                        "T": T, "R": 1 - Din, "loss": Din - sum(T.values()), "T_3f": T3, "window_change": stat,
                        "contrast_dB": 10 * math.log10(max(T[want], 1e-12) / max(T[wrong], 1e-12))}
        rec["t_s"] = round(time.time() - t0, 1)
        res[key] = rec
        json.dump(res, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        log(f"[nlr-spec] {key} GHz | " + " | ".join(
            f"{lev} a {r['a']:.2f} ({r['P_inc_nW']:.3f} nW): A {r['T']['A']:.3f} B {r['T']['B']:.3f} R {r['R']:.3f} "
            f"C {r['contrast_dB']:+.1f} dB wc {r['window_change']:.1e}" for lev, r in ((l, rec[l]) for l in levels)) + f" | {rec['t_s']} s")
        del inst
        gc.collect()
        if F.DEV == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
