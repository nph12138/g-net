from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MIMIC_ROOT = Path("/mnt/sda/nph/data/mimic-iv-3.1")
SOURCE = ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_clinical_static_24h_5step.h5"
OUTPUT = ROOT / "data" / "mimic" / "ninth_non_icu_liver" / "mimic_non_icu_liver_core_clinical_treatment_24h_5step.h5"

TREATMENT_PATTERNS = {
    "tx_antibiotics": r"\b(?:vancomycin|cef|piperacillin|tazobactam|meropenem|azithromycin|levofloxacin|ciprofloxacin|metronidazole|ampicillin|amoxicillin|doxycycline|linezolid|ertapenem|gentamicin|trimethoprim|sulfamethoxazole|zosyn|flagyl)\b",
    "tx_insulin": r"\binsulin\b",
    "tx_corticosteroids": r"(?:prednisone|methylprednisolone|hydrocortisone|dexamethasone|cortef|solu-medrol)",
    "tx_lactulose_rifaximin": r"(?:lactulose|rifaximin)",
    "tx_diuretics": r"(?:furosemide|lasix|spironolactone|torsemide|bumetanide|metolazone)",
    "tx_albumin_infusion": r"\balbumin\b",
    "tx_vasopressor_proxy": r"(?:norepinephrine|levophed|phenylephrine|vasopressin|epinephrine|dopamine|dobutamine|midodrine)",
    "tx_anticoagulant": r"(?:heparin|enoxaparin|warfarin|apixaban|rivaroxaban)",
    "tx_statin": r"(?:atorvastatin|simvastatin|rosuvastatin|pravastatin)",
    "tx_noninsulin_glucose_lowering": r"(?:metformin|glipizide|glyburide|sitagliptin|empagliflozin|liraglutide|semaglutide)",
}


def decode(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def write_str_array(group, name: str, values: list[str]) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def collect_hadm_admittime() -> pd.DataFrame:
    with h5py.File(SOURCE, "r") as h5:
        hadms = []
        for split in ["train", "val", "test"]:
            for hadm in h5[f"{split}/hadm_ids"][()].astype("int64"):
                hadms.append(int(hadm))
    admissions = pd.read_csv(
        MIMIC_ROOT / "hosp" / "admissions.csv",
        usecols=["hadm_id", "admittime"],
    )
    admissions = admissions[admissions["hadm_id"].isin(hadms)].copy()
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    return admissions


def extract_treatment_flags(admissions: pd.DataFrame) -> dict[int, np.ndarray]:
    hadms = set(admissions["hadm_id"].astype(int))
    admit = admissions.set_index("hadm_id")["admittime"]
    n_treat = len(TREATMENT_PATTERNS)
    flags = {int(hadm): np.zeros((5, n_treat), dtype="float32") for hadm in hadms}

    for chunk in pd.read_csv(
        MIMIC_ROOT / "hosp" / "prescriptions.csv",
        usecols=["hadm_id", "starttime", "drug"],
        chunksize=500_000,
        low_memory=False,
    ):
        chunk = chunk[chunk["hadm_id"].isin(hadms)].copy()
        if chunk.empty:
            continue
        chunk["starttime"] = pd.to_datetime(chunk["starttime"], errors="coerce")
        chunk = chunk.merge(admit.rename("admittime"), left_on="hadm_id", right_index=True, how="left")
        hours = (chunk["starttime"] - chunk["admittime"]).dt.total_seconds() / 3600.0
        chunk = chunk[(hours >= 0) & (hours < 120)].copy()
        if chunk.empty:
            continue
        bins = (hours.loc[chunk.index].to_numpy() // 24).astype(int)
        drug = chunk["drug"].astype(str).str.lower()
        for treat_idx, pattern in enumerate(TREATMENT_PATTERNS.values()):
            mask = drug.str.contains(pattern, regex=True, na=False).to_numpy()
            if not mask.any():
                continue
            for hadm, bin_idx in zip(chunk.loc[mask, "hadm_id"].astype(int), bins[mask]):
                flags[int(hadm)][int(bin_idx), treat_idx] = 1.0
    return flags


def main() -> None:
    admissions = collect_hadm_admittime()
    treatment_by_hadm = extract_treatment_flags(admissions)
    treatment_names = list(TREATMENT_PATTERNS)

    if OUTPUT.exists():
        OUTPUT.unlink()
    with h5py.File(SOURCE, "r") as src, h5py.File(OUTPUT, "w") as dst:
        old_features = decode(src["meta/feature_names"][()])
        new_features = old_features + treatment_names
        meta = dst.create_group("meta")
        write_str_array(meta, "feature_names", new_features)
        write_str_array(meta, "state_feature_names", new_features)
        write_str_array(meta, "treatment_feature_names", treatment_names)
        for key in ["static_feature_names", "static_names", "omitted_feature_names"]:
            if f"meta/{key}" in src:
                write_str_array(meta, key, decode(src[f"meta/{key}"][()]))
        for key in ["time_bin_hours", "num_steps", "itemid_mapping_json"]:
            if f"meta/{key}" in src:
                meta.create_dataset(key, data=src[f"meta/{key}"][()])

        for split in ["train", "val", "test"]:
            sg = src[split]
            g = dst.create_group(split)
            hadms = sg["hadm_ids"][()].astype("int64")
            tx = np.stack([treatment_by_hadm[int(h)] for h in hadms]).astype("float32")
            for key in ["outputs", "prev_outputs"]:
                g.create_dataset(key, data=np.concatenate([sg[key][()].astype("float32"), tx], axis=-1))
            for key in ["feature_mask_outputs", "prev_output_mask"]:
                # Treatments are observed input channels, but they are not
                # prediction targets. Target masking below keeps biomarker
                # loss/metrics unchanged.
                g.create_dataset(key, data=np.concatenate([sg[key][()].astype("float32"), np.ones_like(tx)], axis=-1))
            target_mask = np.concatenate([sg["target_mask"][()].astype("float32"), np.zeros_like(tx)], axis=-1)
            g.create_dataset("target_mask", data=target_mask)
            for key in [
                "active_entries",
                "sequence_lengths",
                "static_features",
                "dates",
                "auxiliary_time_delta",
                "current_treatments",
                "prev_treatments",
                "feature_mask_treatments",
                "vitals",
                "feature_mask_vitals",
                "hadm_ids",
                "subject_ids",
            ]:
                if key in sg:
                    g.create_dataset(key, data=sg[key][()])
            if "patient_ids" in sg:
                write_str_array(g, "patient_ids", decode(sg["patient_ids"][()]))

    print(f"Saved treatment-aware ninth dataset to {OUTPUT}")


if __name__ == "__main__":
    main()
