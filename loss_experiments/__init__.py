import os

# POT imports JAX when it is installed; keep JAX from reserving most of the GPU memory.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
