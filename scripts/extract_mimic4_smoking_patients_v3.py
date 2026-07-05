from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

MIMIC_DATA_DIR = Path("/mnt/sda/nph/data/mimic-iv-3.1")
OUTPUT_FILE = Path("data/processed/mimic4_with_smoking.h5")

SMOKING_ICD_CODES = {
    "icd9": ["3051", "V1582", "E8694", "6490", "6491", "6492", "6493", "6494"],
    "icd10": [
        "F172", "F1720", "F17200", "F17201", "F17203", "F17209",
        "F1721", "F17210", "F17211", "F17213", "F17219",
        "F1722", "F17220", "F17221", "F17223", "F17228", "F17229",
        "Z87722", "O9933", "O99330", "O99331", "O99332", "O99333", "O99334", "O99335",
        "T652", "T6520", "T6521", "T6522", "T6523", "T6524",
        "Z715", "Z7150", "Z7151", "Z7152", "Z7153", "Z716",
    ],
}

ALCOHOL_ICD_CODES = {
    "icd9": [
        "291", "2910", "2911", "2912", "2913", "2914", "2915", "29181", "29182", "29189", "2919",
        "303", "3030", "30300", "30301", "30302", "30303",
        "3039", "30390", "30391", "30392", "30393",
        "305", "3050", "30500", "30501", "30502", "30503",
        "3575", "4255", "53530", "53531", "5710", "5711", "5712", "5713",
        "980", "9800", "9801", "9802", "9803",
    ],
    "icd10": [
        "E80", "E800", "E801", "E802", "E803", "E804", "E805", "E806", "E807", "E808", "E809",
        "K70", "K700", "K701", "K702", "K703", "K704", "K709",
        "K730", "K731", "K732", "K734", "K738", "K739",
        "T510", "T511", "T512", "T513", "T518", "T518X", "T518X1", "T518X2", "T518X3", "T518X4",
        "T519", "T5191", "T5191X", "T5192", "T5192X", "T5193", "T5193X", "T5194", "T5194X",
        "Y90", "Y90Y91", "Y90", "Y90Y91", "Z714", "Z7141", "Z7142", "Z812",
        "F10", "F101", "F102", "F103", "F104", "F105", "F106", "F107", "F108", "F109",
    ],
}

VITAL_LIST = [
    'heart_rate', 'sbp', 'dbp', 'mbp', 'resp_rate', 'temperature', 'spo2',
    'glucose', 'bicarbonate', 'bun', 'creatinine', 'chloride', 'sodium',
    'potassium', 'hematocrit', 'hemoglobin', 'platelet',
]

STATIC_LIST = ['gender', 'age', 'race']

MAX_SEQ = 60
MIN_SEQ = 5
MIN_VITAL_COVERAGE = 0.20

ITEM_MAP = {
    'heart_rate': [220045],
    'sbp': [220179],
    'dbp': [220180],
    'mbp': [220052, 220181, 225312],
    'resp_rate': [220210],
    'temperature': [223761, 223762],
    'spo2': [220277],
    'glucose': [220621, 225664, 226537],
    'bicarbonate': [227060, 50882],
    'bun': [220538, 51068],
    'creatinine': [220604, 52554],
    'chloride': [220730, 50902],
    'sodium': [220734, 50983],
    'potassium': [220640, 51003],
    'hematocrit': [220545, 51480],
    'hemoglobin': [220228, 51478],
    'platelet': [220635, 51214],
}


def get_all_target_icd_codes() -> set:
    all_codes = set()
    all_codes.update(SMOKING_ICD_CODES["icd9"])
    all_codes.update(SMOKING_ICD_CODES["icd10"])
    all_codes.update(ALCOHOL_ICD_CODES["icd9"])
    all_codes.update(ALCOHOL_ICD_CODES["icd10"])
    return all_codes


def get_smoking_codes_flat() -> set:
    return set(SMOKING_ICD_CODES["icd9"] + SMOKING_ICD_CODES["icd10"])


def filter_target_icustays() -> pd.DataFrame:
    logger.info("Step 1: Filtering ICU stays with smoking/alcohol ICD codes...")

    target_icd_codes = get_all_target_icd_codes()

    diagnoses = pd.read_csv(
        MIMIC_DATA_DIR / "hosp" / "diagnoses_icd.csv",
        dtype={"icd_code": str},
    )

    icustays = pd.read_csv(
        MIMIC_DATA_DIR / "icu" / "icustays.csv",
        usecols=["subject_id", "hadm_id", "stay_id", "intime", "outtime"],
    )

    admissions = pd.read_csv(
        MIMIC_DATA_DIR / "hosp" / "admissions.csv",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime"],
    )

    patients = pd.read_csv(
        MIMIC_DATA_DIR / "hosp" / "patients.csv",
        usecols=["subject_id", "gender", "anchor_age"],
    )

    diagnoses["icd_code"] = diagnoses["icd_code"].str.strip()
    target_dx = diagnoses[diagnoses["icd_code"].isin(target_icd_codes)].copy()

    target_hadm_ids = set(target_dx["hadm_id"].unique())
    logger.info(f"  Found {len(target_hadm_ids)} admissions with smoking/alcohol codes")

    smoking_codes = get_smoking_codes_flat()
    target_dx["is_smoking_icd"] = target_dx["icd_code"].isin(smoking_codes)

    smoking_per_hadm = target_dx.groupby("hadm_id")["is_smoking_icd"].max()

    target_icustays = icustays[icustays["hadm_id"].isin(target_hadm_ids)].copy()

    target_icustays = target_icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left")
    target_icustays = target_icustays.merge(patients, on="subject_id", how="left")
    target_icustays["is_smoking"] = target_icustays["hadm_id"].map(smoking_per_hadm).fillna(False).astype(int)

    target_icustays["intime"] = pd.to_datetime(target_icustays["intime"])
    target_icustays["outtime"] = pd.to_datetime(target_icustays["outtime"])

    n_smoking = target_icustays["is_smoking"].sum()
    logger.info(f"  Found {len(target_icustays)} ICU stays ({n_smoking} smokers)")

    return target_icustays


def extract_vitals_for_stays(target_stay_ids: set) -> pd.DataFrame:
    logger.info("Step 2: Extracting vitals for target ICU stays...")

    target_items = set()
    for ids in ITEM_MAP.values():
        target_items.update(ids)

    all_target_ids = target_stay_ids | target_items

    target_stay_ids_str = {str(sid) for sid in target_stay_ids}

    vitals_list = []
    chunk_count = 0
    total_rows = 0

    for chunk in pd.read_csv(
        MIMIC_DATA_DIR / "icu" / "chartevents.csv",
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        chunksize=10_000_000,
        low_memory=False,
    ):
        chunk_count += 1
        total_rows += len(chunk)

        filtered = chunk[
            (chunk["stay_id"].isin(target_stay_ids)) &
            (chunk["itemid"].isin(target_items))
        ]

        if not filtered.empty:
            vitals_list.append(filtered[["stay_id", "charttime", "itemid", "valuenum"]])

        if chunk_count % 5 == 0:
            logger.info(f"  Processed chunk {chunk_count}, total rows: {total_rows:,}, found: {sum(len(v) for v in vitals_list):,}")

    if vitals_list:
        vitals_df = pd.concat(vitals_list, ignore_index=True)
        vitals_df["charttime"] = pd.to_datetime(vitals_df["charttime"])
        logger.info(f"  Loaded {len(vitals_df):,} vital records for target stays")
    else:
        vitals_df = pd.DataFrame(columns=["stay_id", "charttime", "itemid", "valuenum"])
        logger.info("  No vital records found")

    return vitals_df


def compute_global_means(vitals_df: pd.DataFrame) -> np.ndarray:
    global_mean_vec = np.zeros(len(VITAL_LIST), dtype=np.float32)

    for feat_idx, feat_name in enumerate(VITAL_LIST):
        ids = ITEM_MAP.get(feat_name, [])
        if not ids or vitals_df.empty:
            global_mean_vec[feat_idx] = 0.0
            continue
        feat_vals = vitals_df[vitals_df["itemid"].isin(ids)]["valuenum"].dropna()
        if len(feat_vals) == 0:
            global_mean_vec[feat_idx] = 0.0
        else:
            global_mean_vec[feat_idx] = np.float32(feat_vals.mean())

    return global_mean_vec


def build_patient_sequences(
    icustays_df: pd.DataFrame,
    vitals_df: pd.DataFrame,
    global_mean_vec: np.ndarray,
) -> Dict:
    logger.info("Step 3: Building longitudinal patient sequences...")

    out_outcomes = []
    out_outcomes_values = []
    out_outcomes_mask = []
    out_treatments = []
    out_static = []
    out_patient_ids = []
    out_smoking_status = []

    valid_count = 0
    dropped_coverage = 0

    stay_ids = icustays_df["stay_id"].unique()
    total_stays = len(stay_ids)
    logger.info(f"  Processing {total_stays} ICU stays...")

    for i, stay_id in enumerate(stay_ids):
        if i % 1000 == 0 and i > 0:
            logger.info(f"    Progress: {i}/{total_stays} (valid: {valid_count}, dropped: {dropped_coverage})")

        stay_row = icustays_df[icustays_df["stay_id"] == stay_id].iloc[0]
        start_time = stay_row["intime"]
        end_time = stay_row["outtime"]

        try:
            grid = pd.date_range(start_time, end_time, freq="H")
        except:
            continue

        if len(grid) < MIN_SEQ:
            dropped_coverage += 1
            continue

        grid = grid[:MAX_SEQ]
        L = len(grid)

        v_mat = np.full((L, len(VITAL_LIST)), np.nan, dtype=np.float32)

        s_vitals = vitals_df[vitals_df["stay_id"] == stay_id]

        for t_idx, t in enumerate(grid):
            w_start = t
            w_end = t + pd.Timedelta(hours=1)

            v_win = s_vitals[
                (s_vitals["charttime"] >= w_start) & (s_vitals["charttime"] < w_end)
            ]

            if not v_win.empty:
                grp = v_win.groupby("itemid")["valuenum"].mean()
                for feat_idx, feat_name in enumerate(VITAL_LIST):
                    ids = ITEM_MAP.get(feat_name, [])
                    vals = [grp[i] for i in ids if i in grp.index]
                    if vals:
                        v_mat[t_idx, feat_idx] = np.mean(vals)

        observed_mask = ~np.isnan(v_mat)
        coverage = float(observed_mask.mean())

        if coverage <= MIN_VITAL_COVERAGE:
            dropped_coverage += 1
            continue

        observed_mask_float = observed_mask.astype(np.float32)
        v_ffill = pd.DataFrame(v_mat).ffill().values.astype(np.float32)
        nan_idx = np.where(np.isnan(v_ffill))
        if len(nan_idx[0]) > 0:
            v_ffill[nan_idx] = global_mean_vec[nan_idx[1]]
        v_imputed = np.nan_to_num(v_ffill, nan=0.0).astype(np.float32)

        treatment_vec = np.zeros((L, 1), dtype=np.float32)

        pad_len = MAX_SEQ - L

        v_values_padded = np.pad(
            v_imputed, ((0, pad_len), (0, 0)), "constant", constant_values=0.0
        ).astype(np.float32)
        v_mask_padded = np.pad(
            observed_mask_float, ((0, pad_len), (0, 0)), "constant", constant_values=0.0
        ).astype(np.float32)
        v_padded = np.concatenate([v_values_padded, v_mask_padded], axis=1).astype(np.float32)
        t_padded = np.pad(
            treatment_vec, ((0, pad_len), (0, 0)), "constant"
        ).astype(np.float32)

        gender_code = 0.0 if stay_row["gender"] == "M" else 1.0
        age = float(stay_row["anchor_age"]) if pd.notna(stay_row["anchor_age"]) else 0.0

        static = np.array([gender_code, age, 0.0], dtype=np.float32)

        out_outcomes.append(v_padded)
        out_outcomes_values.append(v_values_padded)
        out_outcomes_mask.append(v_mask_padded)
        out_treatments.append(t_padded)
        out_static.append(static)
        out_patient_ids.append(str(stay_id))
        out_smoking_status.append(float(stay_row["is_smoking"]))

        valid_count += 1

    logger.info(f"  Generated {valid_count} valid patient sequences")
    logger.info(f"  Dropped {dropped_coverage} sequences (too short or low coverage)")

    return {
        "outcomes": np.stack(out_outcomes) if out_outcomes else np.array([]),
        "outcomes_values": np.stack(out_outcomes_values) if out_outcomes_values else np.array([]),
        "outcomes_mask": np.stack(out_outcomes_mask) if out_outcomes_mask else np.array([]),
        "treatments": np.stack(out_treatments) if out_treatments else np.array([]),
        "static": np.stack(out_static) if out_static else np.array([]),
        "patient_ids": out_patient_ids,
        "smoking_status": np.array(out_smoking_status) if out_smoking_status else np.array([]),
    }


def create_h5_dataset(data: Dict, output_path: Path) -> None:
    logger.info("Step 4: Creating H5 dataset with train/val/test splits...")

    n_samples = len(data["patient_ids"])
    if n_samples == 0:
        logger.error("No data to save")
        return

    indices = np.arange(n_samples)
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=42
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.12, random_state=42
    )

    n_train = len(train_idx)
    n_val = len(val_idx)
    n_test = len(test_idx)

    smoking_train = int(data["smoking_status"][train_idx].sum())
    smoking_val = int(data["smoking_status"][val_idx].sum())
    smoking_test = int(data["smoking_status"][test_idx].sum())

    logger.info(f"  Split sizes:")
    logger.info(f"    train: {n_train} ({smoking_train} smokers)")
    logger.info(f"    val: {n_val} ({smoking_val} smokers)")
    logger.info(f"    test: {n_test} ({smoking_test} smokers)")

    splits = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }

    with h5py.File(output_path, "w") as f:
        for split_name, split_idx in splits.items():
            grp = f.create_group(split_name)

            grp.create_dataset(
                "outcomes",
                data=data["outcomes"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "outcomes_values",
                data=data["outcomes_values"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "outcomes_mask",
                data=data["outcomes_mask"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "treatments",
                data=data["treatments"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "covariates",
                data=data["static"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "patient_ids",
                data=np.array(data["patient_ids"])[split_idx].astype('S50'),
            )
            grp.create_dataset(
                "smoking_status",
                data=data["smoking_status"][split_idx],
            )

        meta = f.create_group("meta")
        meta.create_dataset("feature_names", data=VITAL_LIST)
        meta.create_dataset("static_names", data=STATIC_LIST)
        meta.attrs["n_features"] = len(VITAL_LIST)
        meta.attrs["n_vitals"] = len(VITAL_LIST)
        meta.attrs["n_static"] = len(STATIC_LIST)
        meta.attrs["max_seq_length"] = MAX_SEQ
        meta.attrs["n_total_samples"] = n_samples
        meta.attrs["n_smokers"] = int(data["smoking_status"].sum())

    logger.info(f"  Saved H5 dataset to {output_path}")


def verify_output(h5_path: Path) -> None:
    logger.info("Step 5: Verifying output dataset...")
    import json

    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                grp = f[split]
                outcomes = grp["outcomes"][()]
                smoking = grp["smoking_status"][()]
                logger.info(f"  {split}:")
                logger.info(f"    outcomes shape: {outcomes.shape}")
                logger.info(f"    smokers: {smoking.sum():.0f} / {len(smoking)}")


def main():
    logger.info("=" * 60)
    logger.info("MIMIC-IV Smoking/Alcohol Patient Data Extraction")
    logger.info("Data is on local disk - NO NETWORK COST")
    logger.info("=" * 60)

    icustays_df = filter_target_icustays()

    target_stay_ids = set(icustays_df["stay_id"].unique())

    vitals_df = extract_vitals_for_stays(target_stay_ids)

    global_mean_vec = compute_global_means(vitals_df)

    data = build_patient_sequences(icustays_df, vitals_df, global_mean_vec)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    create_h5_dataset(data, OUTPUT_FILE)

    verify_output(OUTPUT_FILE)

    logger.info("=" * 60)
    logger.info("Extraction COMPLETE!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
