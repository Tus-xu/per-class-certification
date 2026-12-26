"""Compile paper tables and vector figures from an accepted aggregate release."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..encoding import sha256_hex
from .release import load_release
from .tables import beta_fit_summary, build_tables, main_effect, write_csv
from .triage import triage_rows


def build_report(
    release_path: str | Path,
    output_dir: str | Path,
    *,
    config_dir: str | Path,
    synthetic: bool = False,
) -> dict:
    """Publish the paper CSVs and vector figures as a new, sealed output directory.

    The release manifest and its aggregate references are the only experimental
    inputs. Synthetic releases require explicit opt-in and carry a fixture label
    in every table and figure.
    """
    output = Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError(f"report output directory already exists: {output}")
    release = load_release(release_path, config_dir, synthetic=synthetic)
    tables = build_tables(release)
    triage, omitted = triage_rows(release)
    try:
        from .figures import PLOT_CONFIG, render_figures
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise RuntimeError("the report command requires the per-class-certification[report] extra") from exc

    figures = {
        f"figure{i}": {
            "status": "generated",
            "source": f"table{i+1}.csv",
            "files": [f"figure{i}.svg", f"figure{i}.pdf"],
        }
        for i in range(1, 4)
    }
    figures["figure4"] = (
        {
            "status": "generated", "source": "figure4_source.csv",
            "files": ["figure4.svg", "figure4.pdf"],
        }
        if triage else {"status": "omitted", "reason": omitted}
    )
    if triage:
        figures["figure4"]["diagnostics_status"] = next(
            (row["error_investigation_status"] for row in triage if "error_investigation_status" in row),
            "unavailable",
        )
    manifest = {
        "schema": "tacl4.paper-report.v1",
        "kind": release.kind,
        "protocol_version": release.protocol.protocol_version,
        "data_revision": release.data_revision,
        "cells": len(release.cells),
        "source_sha256": release.source_hashes,
        "report_code_sha256": {
            source.name: sha256_hex(source.read_bytes())
            for source in sorted(Path(__file__).parent.glob("*.py"))
        },
        "tables": {f"{name}.csv": len(rows) for name, rows in tables.items()},
        "figures": figures,
        "figure_config": dict(PLOT_CONFIG),
        "denominators": {"K_full": "Full semantic label set", "K_eligible": "Common evaluable labels"},
        "source_licensing": "Table 1 identifies upstream dataset and model licenses. Redistribution remains subject to the applicable upstream terms.",
        "primary_same_cost_dp_minus_uniform": main_effect(tables["table4"]),
        "beta_fit": beta_fit_summary(tables["table3"]),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.") as stage:
        rendered = Path(stage) / "report"
        rendered.mkdir()
        for name, rows in tables.items():
            write_csv(rendered / f"{name}.csv", rows)
        if triage:
            write_csv(rendered / "figure4_source.csv", triage)
        render_figures(rendered, tables, triage, release.kind)
        manifest["artifact_sha256"] = {
            path.name: sha256_hex(path.read_bytes()) for path in sorted(rendered.iterdir())
        }
        (rendered / "report_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8", newline="\n",
        )
        if output.exists() or output.is_symlink():
            raise ValueError(f"report output directory already exists: {output}")
        rendered.rename(output)
    return manifest
