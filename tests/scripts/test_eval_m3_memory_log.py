"""PRO-32 AC9: eval_m3 logs a peak-memory figure after each GBT fit and at the
end of main. Source-level guard: running eval_m3 end to end needs month-scale
data."""
import re
from pathlib import Path

EVAL_M3 = Path(__file__).parent.parent.parent / "scripts" / "eval_m3.py"


def test_eval_m3_logs_peak_rss_after_fits():
    source = EVAL_M3.read_text()
    assert "from propagation.memory import peak_rss_mib" in source
    assert len(re.findall(r"peak_rss_mib\(", source)) >= 4
    lines = source.splitlines()
    log_lines = [ln for ln in lines if "peak_rss_mib=" in ln and "print(" in ln]
    assert len(log_lines) >= 3
    # each GBT fit site is followed (within 6 lines) by a peak_rss_mib log line
    fit_sites = [i for i, ln in enumerate(lines) if "GBTModel)().fit(" in ln or
                 '"gbt": GBTModel().fit(' in ln]
    assert len(fit_sites) == 3
    for i in fit_sites:
        assert any("peak_rss_mib=" in ln for ln in lines[i + 1:i + 7]), lines[i]
