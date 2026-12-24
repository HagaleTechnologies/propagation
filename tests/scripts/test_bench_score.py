"""PRO-29 benchmark script (AC12): a small synthetic case end to end."""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "scripts"))
import bench_score  # noqa: E402

from propagation.contract import read_document, validate  # noqa: E402


def test_bench_runs_a_small_case(tmp_path, capsys):
    code = bench_score.main([
        "--work-dir", str(tmp_path), "--tx-fields", "4", "--rx-fields", "4",
        "--horizons", "0,10800", "--trees", "20",
    ])
    out = capsys.readouterr().out
    assert code == 0, out
    record = next(line for line in out.splitlines() if line.startswith("cells="))
    fields = dict(re.findall(r"(\w+)=(\S+)", record))
    assert set(fields) == {"cells", "horizons", "spots", "trees", "wall_s", "peak_rss_mib", "exit", "problems"}
    assert fields["exit"] == "0"
    assert fields["problems"] == "0"
    assert fields["horizons"] == "2"
    assert fields["trees"] == "20"
    assert int(fields["spots"]) > 0
    assert float(fields["wall_s"]) > 0 and float(fields["peak_rss_mib"]) > 0
    document = read_document(tmp_path / "surface.json")
    assert int(fields["cells"]) == document["n_cells"] > 0
    assert validate(document, datetime(2026, 1, 20, 12, 7, tzinfo=timezone.utc)) == []
    assert "OMP_NUM_THREADS=" in out
