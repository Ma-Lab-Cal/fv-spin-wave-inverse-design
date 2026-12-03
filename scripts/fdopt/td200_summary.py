"""Summary of the 200-cycle time-domain validation of the four run17r40 linear designs (runs/fdopt/td200, 2026-10-25):
table (TD last-20-cycle window, TD-normalised P_inc, vs FDFD) -> runs/fdopt/td200/summary.json and the ring-up figure
runs/fdopt/td200/td200_ringup.png."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "runs/fdopt/td200"
ORDER = [("triway3f350sym_2.800", "1:3 splitter, 2.8 GHz"), ("lpf_h350sym_2.6", "LPF pass, 2.6 GHz"), ("lpf_h350sym_2.8", "LPF stop, 2.8 GHz"),
         ("demux_h350_f1", "demux f1, 2.6 GHz"), ("demux_h350_f2", "demux f2, 2.8 GHz"), ("modesplit_h350_m1", "mode splitter m1, 2.6 GHz"),
         ("modesplit_h350_m2", "mode splitter m2, 2.6 GHz")]
rows = []
fig, axs = plt.subplots(2, 4, figsize=(15, 6.4), sharex=True)
for ax, (key, title) in zip(axs.flat, ORDER):
    r = json.load(open(glob.glob(f"{ROOT}/{key}/td_*.json")[0]))
    fd, w = r["fdfd"]["res"], r["windows"]["last20"]
    td = w["ro_tdP"]
    dT = max(abs(td["T"][p] - fd["T"][p]) for p in fd["T"])
    ex = r.get("extrapolated")
    last = r["hist"][-1]
    rows.append({"channel": key, "title": title, "fdfd": fd, "td_last20": td, "max_abs_dT": dT, "abs_dR": abs(td["R"] - fd["R"]),
                 "field_rel_L2": w["rel_fd"], "amp_ratio": w["ratio"][0], "phase_rad": w["ratio"][1], "last_block_change": last["rel_prev"],
                 "P_inc_ratio_td_fd": r["td_ref"]["P_inc"] / r["fdfd"]["P_inc"], "h0_scale": r["h0_scale"],
                 "extrapolated": None if not ex else {"T": ex["ro_tdP"]["T"], "R": ex["ro_tdP"]["R"], "efold_cycles": ex["efold_cycles"],
                                                       "max_abs_dT": max(abs(ex["ro_tdP"]["T"][p] - fd["T"][p]) for p in fd["T"])}})
    cyc = [h["cycles"] for h in r["hist"]]
    for i, p in enumerate(fd["T"]):
        c = f"C{i}"
        ax.plot(cyc, [h["ro_tdP"]["T"][p] for h in r["hist"]], color=c, lw=1.6, label=f"T {p}")
        ax.axhline(fd["T"][p], color=c, ls="--", lw=1)
    ax.plot(cyc, [h["ro_tdP"]["R"] for h in r["hist"]], color="0.4", lw=1.2, label="R")
    ax.axhline(fd["R"], color="0.4", ls="--", lw=0.8)
    ax.set_title(f"{title}\nmax |ΔT| {dT:.1e}, field L2 {w['rel_fd']:.1e}", fontsize=9.5)
    ax.set_ylim(-0.03, 1.03); ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right", frameon=True)
for ax in axs[1]:
    ax.set_xlabel("cycles")
for ax in axs[:, 0]:
    ax.set_ylabel("fraction of incident power")
axs.flat[-1].axis("off")
axs.flat[-1].text(0.02, 0.5, "solid: NeuralMag time-domain LLG\n(dopri5, tol 1e-7), per 10-cycle block\n"
                  "dashed: FDFD (optimiser's solver)\n\nTD readout normalised by its own\nstraight-lead reference (200 cycles)\n"
                  "table values: last 20 cycles", fontsize=9, va="center")
fig.suptitle("Time-domain validation of the four 40 nm-rule linear designs (200 cycles)", fontsize=12)
fig.tight_layout()
os.makedirs(ROOT, exist_ok=True)
fig.savefig(os.path.join(ROOT, "td200_ringup.png"), dpi=130)
json.dump(rows, open(f"{ROOT}/summary.json", "w"), indent=1)
for x in rows:
    fdT = " ".join(f"{p} {v:.4f}" for p, v in x["fdfd"]["T"].items()); tdT = " ".join(f"{p} {v:.4f}" for p, v in x["td_last20"]["T"].items())
    e = x["extrapolated"]
    print(f"{x['title']:27s} FDFD {fdT} R {x['fdfd']['R']:.4f} | TD {tdT} R {x['td_last20']['R']:.4f} | max|dT| {x['max_abs_dT']:.1e} |dR| "
          f"{x['abs_dR']:.1e} | L2 {x['field_rel_L2']:.1e} phase {x['phase_rad']:.4f} | blk {x['last_block_change']:.1e} | Pinc {x['P_inc_ratio_td_fd']:.5f}"
          + (f" | extrap max|dT| {e['max_abs_dT']:.1e} (e-fold {e['efold_cycles']:.0f})" if e else ""))
