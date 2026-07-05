from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import complete_cross_domain_transfer as base


ROOT = Path(__file__).resolve().parents[1]


def write_ninth_doc(summary: pd.DataFrame, gap: pd.DataFrame, adapt: pd.DataFrame, latent_metrics: pd.DataFrame, audit: dict) -> None:
    main = summary[
        [
            "source_domain",
            "target_domain",
            "model",
            "setting",
            "seeds",
            "macro_rmse_mean",
            "macro_rmse_sd",
            "macro_mae_mean",
            "macro_r2_mean",
        ]
    ].copy()
    lines = [
        "# Ninth Cross-domain Transfer: Non-ICU Liver MIMIC",
        "",
        "## Status",
        "",
        "Completed.",
        "",
        "## Shared Core Panel",
        "",
        ", ".join(base.SHARED_FEATURES),
        "",
        "## Main Results",
        "",
        main.to_markdown(index=False),
        "",
        "## Transfer Gap",
        "",
        gap[
            [
                "source_domain",
                "target_domain",
                "model",
                "setting",
                "macro_rmse_mean",
                "in_domain_rmse",
                "transfer_gap",
            ]
        ].to_markdown(index=False),
        "",
        "## Latent Adaptation Gain",
        "",
        adapt.to_markdown(index=False) if not adapt.empty else "No latent adaptation rows.",
        "",
        "## Latent Alignment",
        "",
        latent_metrics.to_markdown(index=False),
        "",
        "## Completion Audit",
        "",
        "```json",
        json.dumps(audit, indent=2),
        "```",
    ]
    text = "\n".join(lines)
    (ROOT / "docs" / "ninth_non_icu_liver_transfer_results.md").write_text(text, encoding="utf-8")
    (base.OUT_DIR / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    base.OUT_DIR = ROOT / "results" / "cross_domain" / "ninth_non_icu_liver_transfer"
    base.DATA_DIR = ROOT / "data" / "cross_domain" / "ninth_non_icu_liver"
    base.MIMIC_RAW = ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_24h_5step.h5"
    base.SHARED_FEATURES = ["AST", "ALT", "ALP", "TBIL", "ALB", "PLT", "FIB-4", "BMI"]
    base.MODELS = ["gru", "gru_gnet"]
    base.SEEDS = [0, 1, 2]
    base.write_doc = write_ninth_doc
    base.main()


if __name__ == "__main__":
    main()
