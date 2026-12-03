# source me: NeuralMag settings used for every run (torch backend, CUDA, double precision)
export NM_BACKEND=torch NM_DEVICE=cuda NM_DTYPE=float64 NM_TORCH_COMPILE=False
export MKL_THREADING_LAYER=GNU MKL_SERVICE_FORCE_INTEL=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
