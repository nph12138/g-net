from __future__ import annotations

from pathlib import Path

import complete_association_network_analysis as base


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    base.OUT_DIR = ROOT / "results" / "association_networks" / "ninth_non_icu_liver"
    base.MIMIC_PATH = ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_24h_5step.h5"
    base.COMMON_FEATURES = ["FIB-4", "AST", "ALT", "PLT", "ALP", "TBIL", "ALB", "BMI", "glucose"]
    base.CORE_FEATURES = ["AST", "ALT", "ALP", "TBIL", "ALB", "PLT", "FIB-4", "BMI", "glucose"]
    base.COUNTERFACTUAL_FEATURES = ["ALT", "AST", "FIB-4", "ALB", "BMI", "glucose"]
    base.N_BOOT = 1000
    base.main()


if __name__ == "__main__":
    main()
