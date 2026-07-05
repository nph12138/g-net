#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, utc_now, write_text


KEYWORDS = ["vci", "counterfactual", "treatment-invariant", "shifted_kl", "AgeGate", "IntentGate", "causal decoder", "CausalTransformer"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit active g-net project for old VCI residues.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "audit")
    args = parser.parse_args()
    code_hits = []
    doc_hits = []
    active_roots = [ROOT / "src", ROOT / "scripts", ROOT / "config", ROOT / "docs"]
    pattern = re.compile("|".join(re.escape(k) for k in KEYWORDS), re.IGNORECASE)
    for root in active_roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".md"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                if pattern.search(text) and "legacy_archive" not in str(path):
                    rel = str(path.relative_to(ROOT))
                    if path.suffix == ".py" and rel != "scripts/audit_project.py" or path.suffix in {".yaml", ".yml"}:
                        code_hits.append(rel)
                    else:
                        doc_hits.append(rel)
    report = ["# Project Audit", "", f"Generated: {utc_now()}", "", "## Active code/config VCI residue hits", ""]
    if code_hits:
        report.extend(f"- `{hit}`" for hit in code_hits)
    else:
        report.append("No active code/config VCI-specific residue hits found.")
    report.extend(["", "## Documentation/audit mentions", ""])
    if doc_hits:
        report.extend(f"- `{hit}`" for hit in doc_hits)
    else:
        report.append("No documentation mentions found.")
    out = ensure_dir(args.output_dir) / "project_audit_latest.md"
    write_text(out, "\n".join(report) + "\n")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
