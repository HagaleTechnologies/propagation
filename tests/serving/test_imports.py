"""The scorer has no second feature path (PRO-29 AC14): AST checks."""
from __future__ import annotations

import ast
from pathlib import Path

SERVING = Path(__file__).resolve().parents[2] / "src" / "propagation" / "serving"
FORBIDDEN = {
    "add_time_features", "add_band_feature", "add_geometry_features", "add_solar_features",
    "add_spaceweather_features", "add_history_features",
}


def _imports(path: Path) -> list[tuple[str, str]]:
    """(module, name) for every import in the file."""
    out = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            out += [(node.module or "", alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            out += [(alias.name, "") for alias in node.names]
    return out


def _names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return names | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}


def test_score_uses_only_the_shared_builders():
    path = SERVING / "score.py"
    imports = _imports(path)
    imported = {name for _, name in imports}
    assert not imported & FORBIDDEN
    assert not FORBIDDEN & _names(path)
    # Modules imported whole could reach the builders by attribute; none is.
    assert not [m for m, name in imports if name == "" and m.startswith("propagation.features")]
    feature_imports = {(m, n) for m, n in imports if m.startswith("propagation.features")}
    assert feature_imports <= {
        ("propagation.features.matrix", "build_feature_matrix"),
        ("propagation.features.matrix", "FEATURE_COLUMNS"),
        ("propagation.features.matrix", "retarget_feature_matrix"),
        ("propagation.features.labels", "build_labels"),
        ("propagation.features.universe", "build_universe"),
        ("propagation.features.uptime", "build_receiver_uptime"),
        ("propagation.features.history", "BAND_ORDER"),
        # Read-only constants the space-weather fill measures its limits with
        # (PRO-34, ADR 0017); no feature builder.
        ("propagation.features.spaceweather", "AVAILABILITY_DELAY"),
        ("propagation.features.spaceweather", "KP_TOLERANCE"),
        ("propagation.features.spaceweather", "F107_TOLERANCE"),
    }
    used = _names(path)
    for builder in ("build_feature_matrix", "build_labels", "build_universe", "build_receiver_uptime"):
        assert builder in used, builder


def test_retarget_reuses_the_time_and_solar_builders():
    """PRO-44: the retarget calls the shared builders and holds no feature formula."""
    path = SERVING.parent / "features" / "matrix.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    func = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "retarget_feature_matrix"
    )
    names = {n.id for n in ast.walk(func) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(func) if isinstance(n, ast.Attribute)}
    assert {"add_time_features", "add_solar_features"} <= names
    assert not names & {"sin", "cos", "ordinal_day", "solar_zenith_deg"}


def test_package_init_does_not_import_score():
    imports = _imports(SERVING / "__init__.py")
    assert imports == []


def test_publish_imports_no_heavy_modules():
    """PRO-30 AC15: a thin host can import the publisher without the scorer."""
    import subprocess
    import sys

    code = (
        "import sys, propagation.serving.publish; "
        "print(sorted(m for m in ('polars', 'lightgbm', 'propagation.serving.score') if m in sys.modules))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "[]"
