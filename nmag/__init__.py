"""NeuralMag-based magnonic inverse design (replicating Voronov et al., npj
Spintronics 2025, and the NeuralMag framework, Abert et al., npj Comput. Mater.
2025). Holes-in-a-field-filled-slab + RBF level-set + plain adjoint gradient.

Run with the env prefix (env.sh):
  env NM_BACKEND=torch NM_DEVICE=cuda NM_DTYPE=float64 MKL_THREADING_LAYER=GNU \
      MKL_SERVICE_FORCE_INTEL=1 OMP_NUM_THREADS=1 \
      python <script>
"""
from . import core, levelset  # noqa: F401
