"""Child-process driver for the PRO-32 fit memory tests (not collected by pytest).

    python tests/models/_mem_driver.py legacy|batch <parquet files...>

Runs one fit leg in this fresh process and prints
`RESULT leg=<leg> rows=<n> peak_mib=<p> best_iter=<k>`. `legacy` is the
frozen pre-PRO-32 in-memory method (`fit_legacy` in
scripts/measure_step_memory.py); `batch` is `GBTModel().fit(parquet_paths=...)`.
"""
import os
import sys
from pathlib import Path

# LightGBM otherwise spawns one OpenMP thread per visible core, regardless of
# a cgroup CPU quota; set before lightgbm is imported.
os.environ["OMP_NUM_THREADS"] = "2"

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "scripts"))


def main(argv: list[str]) -> None:
    leg, paths = argv[0], argv[1:]
    if leg not in ("legacy", "batch") or not paths:
        raise SystemExit(__doc__)
    import polars as pl

    from propagation.memory import peak_rss_mib

    rows = sum(int(pl.scan_parquet(p).select(pl.len()).collect().item()) for p in paths)
    if leg == "legacy":
        from measure_step_memory import fit_legacy

        _, best_iter = fit_legacy(paths)
    else:
        from propagation.models.gbt import GBTModel

        best_iter = GBTModel().fit(parquet_paths=paths).best_iteration
    print(f"RESULT leg={leg} rows={rows} peak_mib={peak_rss_mib():.1f} best_iter={best_iter}")


if __name__ == "__main__":
    main(sys.argv[1:])
