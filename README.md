# Forward-volume spin-wave inverse design: code and data

Code and data for N. Morrison and E. Y. Ma, *Inverse design of spin-wave devices under a lithographic design rule* (submitted to Physical Review Applied).

The repository holds:
- the frequency-domain (FDFD) and nonlinear time-domain solvers;
- the topology optimizer with the in-loop geometric rule;
- the final masks, optimization histories and validation outputs of the five reported devices.

All devices are etched from a 100-nm yttrium iron garnet (YIG) film magnetized out of plane by a 200-mT bias. They are
simulated on a 10-nm grid.

## Layout

```
nmag/                    solver and design-rule package (built on NeuralMag)
  core.py                  absorbing pads, continuous-wave drive and lock-in readout shared by the solvers
  freq.py                  FDFD solver of the LLG equation linearized about the equilibrium (operator, block
                           preconditioner, FGMRES, adjoint)
  tdllg.py                 nonlinear LLG in the time domain (RK4) with a checkpointed discrete adjoint (power router)
  levelset.py              cone (RBF) level-set parameterization
  geomcon.py               minimum-feature penalty (Zhou et al. 2015 indicators)
  minwidth.py              geometric rule (80-nm disk and 40-nm square tests) and its correction
  fabcurv.py               disk structuring elements and curvature tools used by the rule
scripts/fdopt/
  fdopt.py                 optimizer for the four linear devices (continuous, binarization and DRC phases)
  nlr_router.py            optimizer for the nonlinear power router (same phases, time-domain physics)
  nlr_validate.py          router validation: power sweep, linear limit, power steps, bursts, spectra
  nlr_spectrum.py          router spectrum in the time domain at fixed incident power
  spectrum.py              FDFD spectrum of a finished linear design
  td_validate.py           time-domain (NeuralMag) check of a linear design against FDFD
  td200_summary.py         summary table of the time-domain checks
  modal_app.py             optional launcher for the Modal cloud (the runs used one A100-80GB per device)
runs/                    data of the reported designs (paths as produced by the scripts)
```

## Reported designs

| Device (paper) | Directory | Operating point |
|---|---|---|
| 1:3 splitter | `runs/fdopt/run18x40/triway3f350sym` | 2.798 / 2.800 / 2.802 GHz |
| Mode splitter | `runs/fdopt/run17r40/modesplit_h350` | 2.60 GHz, modes 1 and 2 |
| Demultiplexer | `runs/fdopt/run17r40/demux_h350` | 2.60 / 2.80 GHz |
| Low-pass filter | `runs/fdopt/run17r40/lpf_h350sym` | pass 2.60 GHz, stop 2.80 GHz |
| Nonlinear power router | `runs/nlr/router350_paper` | 2.70 GHz, 0.026 / 2.47 nW |

Each design directory contains:

| File | Content |
|---|---|
| `config.env` | settings of the run (environment variables of the scripts) |
| `geom.json` | mesh, design region, leads, ports, material parameters and the straight-lead calibration |
| `seed.json`, `seed_binary.npy` | seed description and the thresholded seed mask (`nx` x `ny`, True = YIG) |
| `history.json` | one record per iteration: phase, step, objective `J` and physical objective `J_phys`, penalties, violating cells `viol`, transmissions `res`, timings |
| `run.log` | optimizer log |
| `p*_s_best*.npy` | cone amplitudes of the best design of each phase (`_legal`: the best design that satisfies the rule) |
| `snap_<phase>_<step>.npy` | simulated binary mask every 10 iterations, `np.packbits`; unpack with `np.unpackbits(a)[:nx*ny].reshape(nx, ny)` |
| `final_s.npy` | cone amplitudes of the reported design |
| `final_rho.npy` | reported mask on the full mesh (`nx` x `ny`, 10-nm cells; 1 = YIG, 1e-7 = etched) |
| `final.json` | reported design: source iteration, rule violations before and after correction (`viol_before`, `viol`), `J_phys`, transmissions `T`, reflection `R` and loss per channel, incident power |
| `final_fields.npz` | FDFD magnetization phasors (M_x, M_y) of the reported design per channel, complex, on the `(nx+1)` x `(ny+1)` nodes |

Validation and spectra:

| Directory | Content |
|---|---|
| `runs/fdopt/td200/<device>_<channel>/` | NeuralMag time-domain integration of each linear design, 200 cycles from rest, against FDFD (`td_*.json`; phasor arrays `x_fd`, `x_td_last100`, `x_extrap`) |
| `runs/fdopt/td200/summary.json` | the seven channels side by side |
| `runs/fdopt/spectrum_r40/<device>/`, `runs/fdopt/spectrum_r18/triway3f350sym/` | FDFD spectra of the linear designs |
| `runs/nlr/router350_paper/validate/` | router validation with 200-cycle integrations (`validate.json`: sweep, linear limit, steps, bursts, spectra; field phasors `x_lo`, `x_hi`, `x_fdfd`) |
| `runs/nlr/router350_paper/validate_dense/` | the same power sweep at 49 further amplitudes (`validate.json`, `sweep` only; a = 28 repeats a point of `validate/` and reproduces it) |
| `runs/nlr/router350_paper/spectrum/` | router spectrum at the two design powers: `spectrum.json` 2.40-3.00 GHz at 10 MHz; `spectrum_fine_1.json`, `spectrum_fine_2.json` 2.6-2.8 GHz at 2.5 MHz between those points (2.70 GHz repeated, identical) |

Ports are labeled by face or by function in the files: 1:3 splitter E, N, S (ports 2, 3, 4 of the paper), mode splitter N,
S (2, 3), demultiplexer BOT, TOP (2, 3), filter out (2), router A, B (2, 3).

## Environment

Python 3.12 with a CUDA build of PyTorch, and `pip install -r requirements.txt`. Source `env.sh` before running. It sets
NeuralMag to the torch backend in double precision.

```bash
source env.sh
python -c "import torch, neuralmag; print(torch.cuda.is_available())"
```

GPU memory: the 1:3 splitter and the mode splitter were optimized on an 80-GB A100; the demultiplexer, the filter and
the router on a 16-GB card.

## Reproducing the runs

Run from the repository root. The reported runs used `config.env` of each directory and two settings that were the
defaults at the time:
- `BEST_HANDOFF=1`: each phase starts from the best design of the previous phase.
- `CLAMP_LEGACY=1`: the one-sided straight-through gradient described in the Supplemental Material.

```bash
source env.sh
# linear devices: <device> = triway3f350sym | modesplit_h350 | demux_h350 | lpf_h350sym
D=runs/fdopt/run17r40/demux_h350
env $(cat $D/config.env) BEST_HANDOFF=1 CLAMP_LEGACY=1 python scripts/fdopt/fdopt.py demux_h350 out/demux_h350

# nonlinear power router
D=runs/nlr/router350_paper
env $(cat $D/config.env) BEST_HANDOFF=1 CLAMP_LEGACY=1 python scripts/fdopt/nlr_router.py run out/router
```

Re-evaluate a reported design without optimizing:

```bash
# FDFD at the operating frequencies (reproduces final.json)
env $(cat runs/fdopt/run17r40/demux_h350/config.env) FREQS=2.6+2.8 python scripts/fdopt/spectrum.py demux_h350 runs/fdopt/run17r40/demux_h350/final_rho.npy out/check
# time-domain check, 200 cycles (H0S=0.05 for the mode splitter)
env $(cat runs/fdopt/run17r40/demux_h350/config.env) CYCLES=200 REF_CYCLES=200 TD_WINS=20,100 REF_WIN=20 TOL=1e-7 \
  H0S=1.0 python scripts/fdopt/td_validate.py demux_h350 f1 runs/fdopt/run17r40/demux_h350/final_rho.npy out/td
# router validation, 200 cycles (validate_dense/: the same command with the amplitudes listed in its validate.json, part "sweep")
env $(cat runs/nlr/router350_paper/config.env) CYC_V=200 AMPS="1+2+2.8+3+5+7+10+13+16+19+22+25+28+30+32+34+37+40" \
  python scripts/fdopt/nlr_validate.py runs/nlr/router350_paper/final_rho.npy out/router_validate
# router spectrum at fixed incident power (the design levels), 200 cycles; spectrum_fine_*: FREQS = the keys of those files
env $(cat runs/nlr/router350_paper/config.env) FREQS=2.40:3.00:0.01 CYC_V=200 P_LO_NW=0.025560326583030223 \
  P_HI_NW=2.4708759727771845 python scripts/fdopt/nlr_spectrum.py runs/nlr/router350_paper/final_rho.npy out/router_spectrum.json
```

The parameterization, the geometric rule and the optimization phases are described in the paper and its Supplemental
Material.
