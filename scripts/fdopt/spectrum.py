"""FDFD spectral response of a finished fdopt design (the four linear devices). For every frequency: the campaign's own operator, absorbers, straight-lead reference calibration
(P_inc at that frequency; m1/m2 eigenmode drives re-derived from the 2-mode pencil fit) and calorimetric readout
(fdopt.readout), i.e. exactly the T / R / loss the optimiser reports, at other frequencies. Per point it also stores the
reference input-lead wavenumber (pencil fit) and, for m1/m2, the launched-mode purity, which flag cutoff / multi-mode ranges.
Usage: python spectrum.py <device> <final_rho.npy> <outdir>
  env FREQS  'a:b:d' (GHz, inclusive) and/or explicit values, joined by '+', e.g. '2.30:3.10:0.01+2.78:2.82:0.002'
      SHARD  'i/n' (every n-th frequency from i), plus the run's solver env (PREC_BUDGET_GB, RESTART, MAXITER, ...)
Writes <outdir>/spectrum_<i>of<n>.json after every frequency (resume-safe: done frequencies are skipped)."""
import gc, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fdopt as F


def grid(spec):
    fs = set()
    for part in spec.split("+"):
        if ":" in part:
            a, b, d = map(float, part.split(":"))
            fs.update(np.round(np.arange(a, b + d / 2, d), 4).tolist())
        elif part:
            fs.add(round(float(part), 4))
    return sorted(fs)


def lead_k(G, x):
    """forward wavenumber (1/m, complex) of the reference wave in the input lead (2-exponential pencil, as analyze.py), the
    pencil residual, and |r| = backward / forward amplitude there (even drive: the straight reference's pad reflection)"""
    lo, hi = G.in_y
    xs = slice(G.s0 + 60, G.x_in)
    C = np.concatenate([x[0][xs, lo:hi + 1], x[1][xs, lo:hi + 1]], 1)
    z, amps, res = F.pencil(C, 2)
    k = 1j * np.log(z) / F.DX[0]
    pw = (np.abs(amps) ** 2).sum(1)
    j = int(np.argmax(pw))
    return [float(k[j].real), float(k[j].imag)], float(res), float(np.sqrt(pw.min() / pw.max()))


def run(dev, rho_path, out, freqs, tag="", commit=None):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"spectrum{tag}.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    os.environ["KEEP_REF"] = "1"
    G = F.Geometry(dev)
    base = G.c["channels"]
    drives = list(dict.fromkeys(ch["drive"] for ch in base))
    targets = {}
    for ch in base:
        targets.setdefault(ch["drive"], ch["targets"])
    state = F.make_state(G.rho_ref)
    rho = torch.tensor(np.load(rho_path).astype(np.float64), dtype=torch.float64, device=F.DEV)
    F.log(f"[spectrum:{dev}] {len(freqs)} frequencies {freqs[0]}..{freqs[-1]} GHz, drives {drives}, {len(res)} already done")
    x0 = {}
    for f in freqs:
        key = f"{f:.4f}"
        if key in res:
            continue
        t0 = time.time()
        G.c["channels"] = [dict(name=d, f0=f * 1e9, drive=d, targets=targets[d]) for d in drives]
        C = F.Campaign.__new__(F.Campaign)
        C.name, C.out, C.G, C.state = dev, out, G, state
        C.S = F.Solver(G, state)
        try:
            C.calibrate()
            kin = {n: lead_k(G, x) for n, x in C.ref_x.items()}
            C.S.x0 = {k: v for k, v in x0.items()}          # warm start from the previous frequency
            with torch.no_grad():
                _, r, stats, _ = C.evaluate(rho, want_grad=False, tol=1e-10)
            x0 = dict(C.S.x0)
            rec = {"f_GHz": f, "res": r, "P_inc": C.P_inc, "k_in": {n: v[0] for n, v in kin.items()},
                   "k_resid": {n: v[1] for n, v in kin.items()}, "r_ref": {n: v[2] for n, v in kin.items()},
                   "iters": {n: st.get("fwd_iters") for n, st in stats.items()},
                   "mode_power_fraction": {n: C.calib[n].get("mode_power_fraction") for n in C.P_inc},
                   "modes": C.calib.get(f"modes@{f:g}"), "t_s": round(time.time() - t0, 1)}
        except Exception as e:                              # e.g. no convergence at a lead cutoff: record and go on
            rec = {"f_GHz": f, "error": repr(e)[:400], "t_s": round(time.time() - t0, 1)}
            x0 = {}
        res[key] = rec
        F.log(f"[spectrum:{dev}] {key} GHz " + (rec.get("error") or " | ".join(
            f"{n}: " + " ".join(f"{p} {v:.3f}" for p, v in rr["T"].items()) + f" R {rr['R']:.3f}" for n, rr in rec["res"].items()))
            + f" | {rec['t_s']} s")
        json.dump(res, open(path + ".tmp", "w"), indent=1, default=float)
        os.replace(path + ".tmp", path)
        if commit:
            commit()
        C.S.release(); del C
        gc.collect()
        if F.DEV == "cuda":
            torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    dev, rho_path, out = sys.argv[1:4]
    fs = grid(os.environ.get("FREQS", "2.30:3.10:0.01"))
    i, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    run(dev, rho_path, out, fs[i::n], tag=f"_{i}of{n}")
