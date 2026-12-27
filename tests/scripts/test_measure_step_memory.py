"""PRO-32 AC8: the per-step peak-memory script's table and child runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import measure_step_memory  # noqa: E402


def test_format_table_renders_markdown():
    table = measure_step_memory.format_table([
        {"step": "labels", "rows": "1000000", "peak_mib": "2048.0", "wall_s": "12.5"},
        {"step": "fit-batch", "rows": "500000", "peak_mib": "512.0", "wall_s": "3.25"},
    ])
    lines = table.splitlines()
    assert lines[0] == "| step | rows | peak_mib | mib_per_1k_rows | wall_s |"
    assert lines[1].startswith("|---")
    assert lines[2] == "| labels | 1,000,000 | 2,048.0 | 2.05 | 12.50 |"
    assert lines[3] == "| fit-batch | 500,000 | 512.0 | 1.02 | 3.25 |"


def test_child_runner_reports_peak():
    stub = "print('progress'); print('RESULT step=stub rows=10 peak_mib=12.5 wall_s=0.10')"
    rec = measure_step_memory.run_child([sys.executable, "-c", stub])
    assert rec == {"step": "stub", "rows": "10", "peak_mib": "12.5", "wall_s": "0.10"}


def test_child_runner_measures_a_real_child_peak(tmp_path):
    """The script's own child mode prints a RESULT line with a real peak."""
    import polars as pl

    from propagation.features.matrix import FEATURE_COLUMNS

    rec = measure_step_memory.run_child([
        sys.executable, measure_step_memory.__file__, "--step", "labels",
        "--workdir", str(tmp_path), "--spots", "2000",
    ])
    assert rec["step"] == "labels"
    assert int(rec["rows"]) > 0
    assert float(rec["peak_mib"]) > 50
    assert pl.scan_parquet(tmp_path / "labels.parquet").select(pl.len()).collect().item() == int(
        rec["rows"]
    )
    assert FEATURE_COLUMNS  # matrix columns importable alongside the script


def _stderr_records(stderr: str) -> list[dict[str, str]]:
    return [
        dict(field.split("=", 1) for field in ln.split()[1:])
        for ln in stderr.splitlines() if ln.startswith("RESULT ")
    ]


def test_result_line_carries_impl():
    """PRO-36 AC7: RESULT lines carry the matrix implementation."""
    stub = "print('RESULT step=matrix impl=bounded rows=10 peak_mib=12.5 wall_s=0.10')"
    rec = measure_step_memory.run_child([sys.executable, "-c", stub])
    assert rec["impl"] == "bounded"
    assert measure_step_memory.format_result(rec) == (
        "RESULT step=matrix impl=bounded rows=10 peak_mib=12.5 wall_s=0.10"
    )
    table = measure_step_memory.format_table([rec, {**rec, "impl": "current"}])
    assert "| matrix bounded | 10 |" in table
    assert "| matrix current | 10 |" in table


def test_matrix_child_refuses_missing_labels(tmp_path):
    """PRO-36 AC7: the matrix child never builds labels inside the measured process."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, measure_step_memory.__file__, "--step", "matrix",
         "--workdir", str(tmp_path), "--spots", "2000"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode != 0
    assert "labels.parquet" in proc.stderr
    assert not (tmp_path / "labels.parquet").exists()


def test_matrix_impl_flag_runs_both_legs(tmp_path):
    """PRO-36 AC7: one matrix child per impl on the same precreated labels."""
    import os
    import subprocess

    proc = subprocess.run(
        [sys.executable, measure_step_memory.__file__, "--steps", "labels,matrix",
         "--matrix-impl", "current,bounded", "--spots", "2000", "--workdir", str(tmp_path)],
        capture_output=True, text=True, check=False, env=dict(os.environ, OMP_NUM_THREADS="2"),
    )
    assert proc.returncode == 0, proc.stderr
    matrix = {r["impl"]: r for r in _stderr_records(proc.stderr) if r["step"] == "matrix"}
    assert set(matrix) == {"current", "bounded"}
    assert all(float(r["peak_mib"]) > 0 for r in matrix.values())
    assert matrix["current"]["rows"] == matrix["bounded"]["rows"]
    assert "| matrix current |" in proc.stdout
    assert "| matrix bounded |" in proc.stdout
