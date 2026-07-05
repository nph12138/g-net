from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIMIC_ROOT = Path("/mnt/sda/nph/data/mimic-iv-3.1")
DEFAULT_H5 = PROJECT_ROOT / "data" / "mimic" / "mimic_masld_like_24h_5step.h5"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "mimic" / "subgroup_design"


MEDICATION_PATTERNS = {
    "antibiotics": r"\b(?:vancomycin|cef|piperacillin|tazobactam|meropenem|azithromycin|levofloxacin|ciprofloxacin|metronidazole|ampicillin|amoxicillin|doxycycline|linezolid|ertapenem|gentamicin|trimethoprim|sulfamethoxazole|zosyn|flagyl)\b",
    "insulin": r"\binsulin\b",
    "corticosteroids": r"(?:prednisone|methylprednisolone|hydrocortisone|dexamethasone|cortef|solu-medrol)",
    "lactulose_or_rifaximin": r"(?:lactulose|rifaximin)",
    "diuretics": r"(?:furosemide|lasix|spironolactone|torsemide|bumetanide|metolazone)",
    "albumin_infusion": r"\balbumin\b",
    "vasopressor_proxy": r"(?:norepinephrine|levophed|phenylephrine|vasopressin|epinephrine|dopamine|dobutamine|midodrine)",
    "anticoagulant": r"(?:heparin|enoxaparin|warfarin|apixaban|rivaroxaban)",
    "statin": r"(?:atorvastatin|simvastatin|rosuvastatin|pravastatin)",
    "glucose_lowering_noninsulin": r"(?:metformin|glipizide|glyburide|sitagliptin|empagliflozin|liraglutide|semaglutide)",
    "ppi": r"(?:omeprazole|pantoprazole|lansoprazole|esomeprazole)",
    "opioid": r"(?:morphine|hydromorphone|oxycodone|fentanyl|tramadol)",
}


def decode_names(values: np.ndarray) -> list[str]:
    return [x.decode() if isinstance(x, bytes) else str(x) for x in values]


def load_h5_cohort(h5_path: Path) -> tuple[pd.DataFrame, list[str], dict[int, np.ndarray]]:
    rows = []
    mask_by_hadm: dict[int, np.ndarray] = {}
    with h5py.File(h5_path, "r") as h5:
        feature_names = decode_names(h5["meta/feature_names"][()])
        for split in ["train", "val", "test"]:
            hadm_ids = h5[f"{split}/hadm_ids"][()].astype("int64")
            subject_ids = h5[f"{split}/subject_ids"][()].astype("int64")
            masks = h5[f"{split}/feature_mask_outputs"][()]
            for i, hadm_id in enumerate(hadm_ids):
                hadm = int(hadm_id)
                rows.append(
                    {
                        "split": split,
                        "hadm_id": hadm,
                        "subject_id": int(subject_ids[i]),
                    }
                )
                mask_by_hadm[hadm] = masks[i]
    return pd.DataFrame(rows), feature_names, mask_by_hadm


def add_diagnosis_flags(cohort: pd.DataFrame, mimic_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    diagnoses = pd.read_csv(
        mimic_root / "hosp" / "diagnoses_icd.csv",
        usecols=["subject_id", "hadm_id", "icd_code", "icd_version"],
    )
    diagnoses = diagnoses[diagnoses["hadm_id"].isin(set(cohort["hadm_id"]))].copy()
    diagnoses["icd_code"] = diagnoses["icd_code"].astype(str).str.upper().str.replace(".", "", regex=False)
    code = diagnoses["icd_code"]
    version = diagnoses["icd_version"]

    flags = pd.DataFrame({"hadm_id": diagnoses["hadm_id"]})
    flags["liver_broad"] = (
        (version.eq(10) & (code.str.match(r"K7[0-7]") | code.str.match(r"B1[89]") | code.str.match(r"C22")))
        | (version.eq(9) & (code.str.match(r"57[0-3]") | code.str.match(r"070") | code.str.match(r"155")))
    )
    flags["fatty_liver_nash"] = (
        (version.eq(10) & (code.str.startswith("K760") | code.str.startswith("K7581")))
        | (version.eq(9) & (code.str.startswith("5718") | code.str.startswith("5719")))
    )
    flags["cirrhosis_portal_failure"] = (
        (
            version.eq(10)
            & (
                code.str.match(r"K70[234]")
                | code.str.match(r"K74")
                | code.str.match(r"K72")
                | code.str.match(r"K76[67]")
                | code.str.match(r"I85")
            )
        )
        | (
            version.eq(9)
            & (
                code.str.startswith("5712")
                | code.str.startswith("5715")
                | code.str.startswith("5716")
                | code.str.startswith("572")
                | code.str.startswith("4560")
                | code.str.startswith("4561")
                | code.str.startswith("4562")
            )
        )
    )
    flags["viral_hepatitis"] = (version.eq(10) & code.str.match(r"B1[89]")) | (version.eq(9) & code.str.match(r"070"))
    flags["alcohol_liver"] = (
        (version.eq(10) & code.str.match(r"K70"))
        | (
            version.eq(9)
            & (
                code.str.startswith("5710")
                | code.str.startswith("5711")
                | code.str.startswith("5712")
                | code.str.startswith("5713")
            )
        )
    )
    flags["diabetes"] = (version.eq(10) & code.str.match(r"E1[0-4]")) | (version.eq(9) & code.str.match(r"250"))
    flags["obesity_dx"] = (version.eq(10) & code.str.match(r"E66")) | (version.eq(9) & code.str.startswith("2780"))
    flags["ckd"] = (version.eq(10) & code.str.match(r"N18")) | (version.eq(9) & code.str.startswith("585"))
    flags["heart_failure"] = (version.eq(10) & code.str.match(r"I50")) | (version.eq(9) & code.str.startswith("428"))
    flags["sepsis"] = (
        (version.eq(10) & (code.str.startswith("A40") | code.str.startswith("A41") | code.str.startswith("R652")))
        | (version.eq(9) & (code.str.startswith("99591") | code.str.startswith("99592") | code.str.startswith("038")))
    )
    flags["aki"] = (version.eq(10) & code.str.match(r"N17")) | (version.eq(9) & code.str.startswith("584"))

    hadm_flags = flags.groupby("hadm_id").max().reset_index()
    cohort = cohort.merge(hadm_flags, on="hadm_id", how="left")
    flag_cols = [c for c in hadm_flags.columns if c != "hadm_id"]
    cohort[flag_cols] = cohort[flag_cols].fillna(False).astype(bool)
    return cohort, diagnoses


def summarize_group(df: pd.DataFrame, name: str) -> dict[str, float | int | str]:
    return {
        "group": name,
        "admissions": len(df),
        "subjects": df["subject_id"].nunique(),
        "mortality": df["hospital_expire_flag"].mean(),
        "los_median": df["los_hours"].median(),
        "los_iqr25": df["los_hours"].quantile(0.25),
        "los_iqr75": df["los_hours"].quantile(0.75),
        "icu_ratio": df["icu_admission"].mean(),
        "liver_broad": df["liver_broad"].mean(),
        "diabetes": df["diabetes"].mean(),
        "obesity_dx": df["obesity_dx"].mean(),
        "ckd": df["ckd"].mean(),
        "hf": df["heart_failure"].mean(),
        "sepsis": df["sepsis"].mean(),
        "aki": df["aki"].mean(),
    }


def build_feature_coverage(
    cohort: pd.DataFrame, feature_names: list[str], mask_by_hadm: dict[int, np.ndarray]
) -> pd.DataFrame:
    subsets = {
        "all_24h_5step": cohort,
        "non_icu_all": cohort[~cohort["icu_admission"]],
        "non_icu_liver_disease": cohort[cohort["liver_broad"] & ~cohort["icu_admission"]],
        "non_icu_fatty_liver_nash": cohort[cohort["fatty_liver_nash"] & ~cohort["icu_admission"]],
        "non_icu_cirrhosis_portal_failure": cohort[
            cohort["cirrhosis_portal_failure"] & ~cohort["icu_admission"]
        ],
    }
    rows = []
    for name, df in subsets.items():
        masks = [mask_by_hadm[int(h)] for h in df["hadm_id"] if int(h) in mask_by_hadm]
        if not masks:
            continue
        mm = np.stack(masks)
        for j, feature in enumerate(feature_names):
            rows.append(
                {
                    "group": name,
                    "feature": feature,
                    "observed_values": int(mm[:, :, j].sum()),
                    "observed_admissions": int((mm[:, :, j].sum(axis=1) > 0).sum()),
                    "missing_fraction": float(1.0 - mm[:, :, j].mean()),
                }
            )
    return pd.DataFrame(rows)


def medication_prevalence(cohort: pd.DataFrame, mimic_root: Path) -> pd.DataFrame:
    non_icu_liver = cohort[cohort["liver_broad"] & ~cohort["icu_admission"]].copy()
    hadms = set(non_icu_liver["hadm_id"].astype(int))
    admittime_by_hadm = pd.to_datetime(non_icu_liver.set_index("hadm_id")["admittime"])
    counts = {key: set() for key in MEDICATION_PATTERNS}
    counts_first5 = {key: set() for key in MEDICATION_PATTERNS}
    examples: dict[str, dict[str, int]] = {key: {} for key in MEDICATION_PATTERNS}

    for chunk in pd.read_csv(
        mimic_root / "hosp" / "prescriptions.csv",
        usecols=["hadm_id", "starttime", "drug"],
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = chunk[chunk["hadm_id"].isin(hadms)].copy()
        if chunk.empty:
            continue
        chunk["drug_lower"] = chunk["drug"].astype(str).str.lower()
        chunk["starttime"] = pd.to_datetime(chunk["starttime"], errors="coerce")
        chunk = chunk.merge(admittime_by_hadm.rename("admittime"), left_on="hadm_id", right_index=True, how="left")
        hours = (chunk["starttime"] - chunk["admittime"]).dt.total_seconds() / 3600.0
        in_first5 = (hours >= 0) & (hours < 120)
        for category, pattern in MEDICATION_PATTERNS.items():
            mask = chunk["drug_lower"].str.contains(pattern, regex=True, na=False)
            if not mask.any():
                continue
            counts[category].update(chunk.loc[mask, "hadm_id"].astype(int).tolist())
            counts_first5[category].update(chunk.loc[mask & in_first5, "hadm_id"].astype(int).tolist())
            for drug, count in chunk.loc[mask, "drug"].value_counts().head(5).items():
                examples[category][drug] = examples[category].get(drug, 0) + int(count)

    rows = []
    denominator = len(hadms)
    for category in MEDICATION_PATTERNS:
        top = sorted(examples[category].items(), key=lambda item: item[1], reverse=True)[:5]
        rows.append(
            {
                "intervention": category,
                "admissions_anytime": len(counts[category]),
                "fraction_anytime": len(counts[category]) / denominator,
                "admissions_first5days": len(counts_first5[category]),
                "fraction_first5days": len(counts_first5[category]) / denominator,
                "top_drug_examples": "; ".join(f"{drug} ({count})" for drug, count in top),
            }
        )
    return pd.DataFrame(rows).sort_values("fraction_first5days", ascending=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_ROOT)
    parser.add_argument("--h5", type=Path, default=DEFAULT_H5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort, feature_names, mask_by_hadm = load_h5_cohort(args.h5)

    admissions = pd.read_csv(
        args.mimic_root / "hosp" / "admissions.csv",
        usecols=[
            "subject_id",
            "hadm_id",
            "admittime",
            "dischtime",
            "admission_type",
            "admission_location",
            "discharge_location",
            "insurance",
            "race",
            "hospital_expire_flag",
        ],
    )
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
    admissions["los_hours"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 3600.0
    cohort = cohort.merge(admissions, on=["subject_id", "hadm_id"], how="left")

    icu = pd.read_csv(args.mimic_root / "icu" / "icustays.csv", usecols=["hadm_id"])
    cohort["icu_admission"] = cohort["hadm_id"].isin(set(icu["hadm_id"].dropna().astype("int64")))
    cohort, diagnoses = add_diagnosis_flags(cohort, args.mimic_root)

    groups = [
        ("all_24h_5step", cohort),
        ("non_icu_all", cohort[~cohort["icu_admission"]]),
        ("icu_all", cohort[cohort["icu_admission"]]),
        ("all_liver_disease", cohort[cohort["liver_broad"]]),
        ("non_icu_liver_disease", cohort[cohort["liver_broad"] & ~cohort["icu_admission"]]),
        ("non_icu_fatty_liver_nash", cohort[cohort["fatty_liver_nash"] & ~cohort["icu_admission"]]),
        (
            "non_icu_cirrhosis_portal_failure",
            cohort[cohort["cirrhosis_portal_failure"] & ~cohort["icu_admission"]],
        ),
        ("non_icu_diabetes", cohort[cohort["diabetes"] & ~cohort["icu_admission"]]),
    ]
    summary = pd.DataFrame([summarize_group(df, name) for name, df in groups])
    summary.to_csv(args.output_dir / "mimic_candidate_subgroup_summary.csv", index=False)

    coverage = build_feature_coverage(cohort, feature_names, mask_by_hadm)
    coverage.to_csv(args.output_dir / "mimic_candidate_subgroup_feature_coverage.csv", index=False)

    labels = pd.read_csv(args.mimic_root / "hosp" / "d_icd_diagnoses.csv")
    labels["icd_code"] = labels["icd_code"].astype(str).str.upper().str.replace(".", "", regex=False)
    non_icu_liver_hadms = set(cohort.loc[cohort["liver_broad"] & ~cohort["icu_admission"], "hadm_id"])
    top = diagnoses[diagnoses["hadm_id"].isin(non_icu_liver_hadms)].merge(
        labels, on=["icd_code", "icd_version"], how="left"
    )
    top_code = top["icd_code"]
    top_version = top["icd_version"]
    liver_mask = (
        top_version.eq(10)
        & (top_code.str.match(r"K7[0-7]") | top_code.str.match(r"B1[89]") | top_code.str.match(r"C22"))
    ) | (top_version.eq(9) & (top_code.str.match(r"57[0-3]") | top_code.str.match(r"070") | top_code.str.match(r"155")))
    top = top[liver_mask]
    (
        top.groupby(["icd_version", "icd_code", "long_title"])["hadm_id"]
        .nunique()
        .sort_values(ascending=False)
        .head(50)
        .reset_index(name="admissions")
        .to_csv(args.output_dir / "non_icu_liver_top_diagnoses.csv", index=False)
    )

    meds = medication_prevalence(cohort, args.mimic_root)
    meds.to_csv(args.output_dir / "non_icu_liver_medication_intervention_prevalence.csv", index=False)
    cohort.to_csv(args.output_dir / "mimic_24h5step_cohort_with_subgroup_flags.csv", index=False)

    print(f"Saved MIMIC subgroup design outputs to {args.output_dir}")


if __name__ == "__main__":
    main()
