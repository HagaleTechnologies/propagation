"""Repo-wide test setup.

Cap LightGBM/OpenMP threads when the shell has not set them: on a busy
many-core host LightGBM otherwise spawns one thread per core and
tests/models/test_gbt.py did not finish within 90 s (PRO-27 plan,
"What I ran in this container"). CI's runner is unaffected; production
code never reads this.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
