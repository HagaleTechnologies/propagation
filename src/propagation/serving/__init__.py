"""Live scoring (PRO-29): `python -m propagation.serving.score` turns recent
spots, a space-weather frame and a model bundle into one v1 prediction-surface
file. See `propagation.serving.score` and docs/serving.md.

This package deliberately does not import `score`: `python -m
propagation.serving.score` would otherwise find the module already imported
and `runpy` would warn.
"""
