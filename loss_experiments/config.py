"""Parameters shared by the loss experiments (generator.py, alignment.py)."""

L_VALUES = [10, 30]  # slice counts
EPS_REL = [1e-1, 1e-2]  # eps = EPS_REL * median squared distance between data points

# Sinkhorn stop rule: potential change < STOP_TOL_REL * median squared distance, checked every
# STOP_CHECK_EVERY iterations, at most STOP_MAX_ITER iterations per step.
STOP_TOL_REL = 1e-5
STOP_CHECK_EVERY = 5
STOP_MAX_ITER = 10_000

SEEDS = [0, 1, 2]
BATCH = 128
EVAL_EVERY = 10
EVAL_POINTS = 500
