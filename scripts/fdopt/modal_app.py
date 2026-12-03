"""Modal launcher for the FDFD re-optimisation campaigns.

One container (one A100) per device; outputs on the Modal volume `magnon-fdopt` under /<tag>/<device>/ (run.log,
history.json, ckpt.pt, snapshots, final_*). Resume-safe: a restarted call continues from ckpt.pt.

    modal run --detach scripts/fdopt/modal_app.py --device triway --tag run1 [--env "N1=150,N2=75"]
    modal volume get magnon-fdopt /run1/triway runs/fdopt/run1/      (fetch)
"""
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GPU = os.environ.get("FDOPT_GPU", "A100-80GB")

NM_ENV = {"NM_BACKEND": "torch", "NM_DEVICE": "cuda", "NM_DTYPE": "float64", "MKL_THREADING_LAYER": "GNU",
          "MKL_SERVICE_FORCE_INTEL": "1", "OMP_NUM_THREADS": "1", "NM_TORCH_COMPILE": "False",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libxrender1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("neuralmag==1.0.0", "torchdiffeq==0.2.5", "sympy==1.14.0", "scipy", "numpy", "pyvista", "tqdm")
    .env(NM_ENV)
    .add_local_dir(os.path.join(ROOT, "nmag"), "/root/repo/nmag", ignore=["__pycache__"])
    .add_local_dir(HERE, "/root/repo/scripts/fdopt", ignore=["__pycache__", "*.html", "*.md"])
)
vol = modal.Volume.from_name("magnon-fdopt", create_if_missing=True)
app = modal.App("magnon-fdopt")


class _Tee:
    def __init__(self, path, stream):
        self.f = open(path, "a", buffering=1)
        self.s = stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)

    def flush(self):
        self.s.flush()
        self.f.flush()


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol},
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def campaign(device: str, tag: str, env: dict):
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo")
    sys.path.insert(0, "/root/repo/scripts/fdopt")
    out = f"/vol/{tag}/{device}"
    os.makedirs(out, exist_ok=True)
    sys.stdout = _Tee(os.path.join(out, "run.log"), sys.stdout)
    import subprocess
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True,
                         text=True).stdout, flush=True)
    import fdopt
    C = fdopt.Campaign(device, out)
    C.commit_cb = vol.commit
    C.run()
    vol.commit()
    return "done"


@app.local_entrypoint()
def main(device: str, tag: str = "run1", env: str = ""):
    e = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    print(f"[modal_app] {device} tag={tag} gpu={GPU} env={e}", flush=True)
    print(campaign.remote(device, tag, e), flush=True)


@app.function(image=image, gpu=GPU, timeout=6 * 3600, volumes={"/vol": vol})
def run_check(script: str, inputs: dict, args: list, env: dict):
    """Run scripts/fdopt/<script> with uploaded input files (name -> bytes); returns every file it wrote to /tmp/out."""
    import subprocess
    os.environ.update({k: str(v) for k, v in env.items()})
    os.makedirs("/tmp/in", exist_ok=True); os.makedirs("/tmp/out", exist_ok=True)
    for name, data in inputs.items():
        open(os.path.join("/tmp/in", name), "wb").write(data)
    p = subprocess.run([sys.executable, f"/root/repo/scripts/fdopt/{script}", *args], cwd="/root/repo",
                       capture_output=True, text=True, env=os.environ.copy())
    outs = {f: open(os.path.join("/tmp/out", f), "rb").read() for f in os.listdir("/tmp/out")}
    return {"stdout": p.stdout, "stderr": p.stderr[-6000:], "rc": p.returncode, "files": outs}


@app.local_entrypoint()
def check(script: str, inputs: str, args: str, outdir: str, env: str = ""):
    """modal run scripts/fdopt/modal_app.py::check --script X --inputs a.npy,b.npy --args "..." --outdir runs/..."""
    e = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    ins = {os.path.basename(p_): open(p_, "rb").read() for p_ in inputs.split(",") if p_}
    r = run_check.remote(script, ins, args.split(), e)
    os.makedirs(outdir, exist_ok=True)
    for f, data in r["files"].items():
        open(os.path.join(outdir, f), "wb").write(data)
    print(r["stdout"]); print("rc", r["rc"]); print(r["stderr"][-3000:] if r["rc"] else "")


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def td_job(dev: str, ch: str, run_tag: str, env: dict):
    """Time-domain validation of /vol/run1/<dev>/final_rho.npy (scripts/fdopt/td_validate.py), outputs and
    checkpoints in /vol/td/<run_tag>/<dev>_<ch>/ (resume-safe)."""
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    out = f"/vol/td/{run_tag}/{dev}_{ch}"
    os.makedirs(out, exist_ok=True)
    sys.stdout = _Tee(os.path.join(out, "run.log"), sys.stdout)
    import td_validate
    td_validate.COMMIT = vol.commit
    td_validate.main([dev, ch, f"/vol/run1/{dev}/final_rho.npy", out])
    vol.commit()
    return "done"


@app.local_entrypoint()
def td(dev: str, ch: str, run_tag: str = "v1", env: str = ""):
    e = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    print(f"[td] {dev} {ch} {run_tag} env={e}", flush=True)
    print(td_job.remote(dev, ch, run_tag, e), flush=True)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def td2_job(dev: str, chs: list, rho: bytes, run_tag: str, env: dict):
    """td_job for any design (2026-10-25): the mask is uploaded (/vol/td/<run_tag>/<dev>_rho.npy) and the channels run one
    after the other in one container, outputs in /vol/td/<run_tag>/<dev>_<ch>/ (resume-safe)."""
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    rp = f"/vol/td/{run_tag}/{dev}_rho.npy"
    os.makedirs(os.path.dirname(rp), exist_ok=True)
    if not os.path.exists(rp):
        open(rp, "wb").write(rho)
    import td_validate
    td_validate.COMMIT = vol.commit
    stdout = sys.stdout
    for ch in chs:
        out = f"/vol/td/{run_tag}/{dev}_{ch}"
        os.makedirs(out, exist_ok=True)
        if any(f.startswith("td_") and f.endswith(".json") for f in os.listdir(out)):
            continue
        sys.stdout = _Tee(os.path.join(out, "run.log"), stdout)
        td_validate.main([dev, ch, rp, out])
        vol.commit()
    sys.stdout = stdout
    return "done"


@app.local_entrypoint()
def td2(dev: str, chs: str, rho: str, run_tag: str = "v2", env: str = ""):
    """modal run --detach scripts/fdopt/modal_app.py::td2 --dev demux_h350 --chs f1,f2 --rho runs/.../final_rho.npy
    --run-tag td200 --env "CYCLES=200;REF_CYCLES=200"   (';'-separated env)"""
    e = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    print(f"[td2] {dev} {chs} {rho} {run_tag} gpu={GPU} env={e}", flush=True)
    print(td2_job.remote(dev, chs.split(","), open(rho, "rb").read(), run_tag, e), flush=True)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def router_job(tag: str, env: dict):
    """Nonlinear power-router campaign (scripts/fdopt/nlr_router.py, time-domain nonlinear LLG); outputs in /vol/<tag>/router/
    (resume-safe: a restarted call continues from ckpt.pt)."""
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    dev = os.environ.get("NLR_DEVICE", "router")
    out = f"/vol/{tag}/{dev}"
    os.makedirs(out, exist_ok=True)
    sys.stdout = _Tee(os.path.join(out, "run.log"), sys.stdout)
    import subprocess
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True,
                         text=True).stdout, flush=True)
    import nlr_router
    C = nlr_router.RouterCampaign(dev, out)
    C.commit_cb = vol.commit
    C.run()
    vol.commit()
    return "done"


@app.local_entrypoint()
def router(tag: str = "nlr1", env: str = ""):
    """modal run --detach scripts/fdopt/modal_app.py::router --tag nlr1 --env "A_LO=3,A_HI=30,CYC=120" """
    e = dict(kv.split("=", 1) for kv in env.split(",") if kv)
    print(f"[modal_app] router tag={tag} gpu={GPU} env={e}", flush=True)
    print(router_job.remote(tag, e), flush=True)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768)
def nlr_check_job(kind: str, rho: str, out: str, args: list, env: dict):
    """Router checks on the volume: kind 'neuralmag' -> td_validate.py (NeuralMag dopri5 float64) for device router channel
    args[0] at H0S from env; kind 'validate' -> nlr_validate.py parts args[0]. rho/out are volume paths under /vol."""
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    o = f"/vol/{out}"
    os.makedirs(o, exist_ok=True)
    sys.stdout = _Tee(os.path.join(o, "run.log"), sys.stdout)
    if kind == "neuralmag":
        os.environ.setdefault("TD_IMPORT", "nlr_router")
        import td_validate
        td_validate.COMMIT = vol.commit
        td_validate.main(["router", args[0], f"/vol/{rho}", o])
    else:
        import nlr_validate
        nlr_validate.main([f"/vol/{rho}", o] + list(args))
    vol.commit()
    return "done"


@app.local_entrypoint()
def nlrcheck(kind: str, rho: str, out: str, args: str = "", env: str = ""):
    e = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    print(f"[nlrcheck] {kind} {rho} -> {out} args={args} env={e}", flush=True)
    print(nlr_check_job.remote(kind, rho, out, [a for a in args.split(",") if a], e), flush=True)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def spectrum_job(dev: str, rho: bytes, tag: str, env: dict):
    """FDFD spectral response of a finished design (scripts/fdopt/spectrum.py); outputs in /vol/spectrum/<tag>/<dev>/
    (spectrum_<shard>.json written after every frequency; resume-safe)."""
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    out = f"/vol/spectrum/{tag}/{dev}"
    os.makedirs(out, exist_ok=True)
    i, n = map(int, os.environ.get("SHARD", "0/1").split("/"))
    sys.stdout = _Tee(os.path.join(out, f"run_{i}of{n}.log"), sys.stdout)
    rp = os.path.join(out, "final_rho.npy")
    if not os.path.exists(rp):
        open(rp, "wb").write(rho)
    import spectrum
    fs = spectrum.grid(os.environ.get("FREQS", "2.30:3.10:0.01"))
    spectrum.run(dev, rp, out, fs[i::n], tag=f"_{i}of{n}", commit=vol.commit)
    vol.commit()
    return "done"


@app.local_entrypoint()
def spectrum(dev: str, rho: str, tag: str = "spec1", env: str = ""):
    """modal run --detach scripts/fdopt/modal_app.py::spectrum --dev lpf_h350sym --rho runs/.../final_rho.npy --tag spec1
    --env "FREQS=2.30:3.10:0.01;SHARD=0/1;RESTART=300"   (';'-separated env)"""
    e = dict(kv.split("=", 1) for kv in env.split(";") if kv)
    print(f"[spectrum] {dev} {rho} tag={tag} gpu={GPU} env={e}", flush=True)
    print(spectrum_job.remote(dev, open(rho, "rb").read(), tag, e), flush=True)
