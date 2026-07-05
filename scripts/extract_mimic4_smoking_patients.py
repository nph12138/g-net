from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Set

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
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

VITAL_FEATURES = [
    "heart_rate", "sbp", "dbp", "mbp", "resp_rate", "temperature", "spo2",
]

LAB_FEATURES = [
    "wbc", "hemoglobin", "platelet", "creatinine", "bun", "glucose",
    "sodium", "potassium", "chloride", "bicarbonate", "hematocrit",
]

ALL_FEATURES = VITAL_FEATURES + LAB_FEATURES

STATIC_FEATURES = ["gender", "age", "race"]

MAX_SEQ_LENGTH = 60
MIN_SEQ_LENGTH = 5
MIN_VITAL_COVERAGE = 0.20


def get_feature_item_ids() -> Dict[str, List[int]]:
    return {
        "heart_rate": [220045],
        "sbp": [220179],
        "dbp": [220180],
        "mbp": [220052, 220181, 225312],
        "resp_rate": [220210],
        "temperature": [223761, 223762],
        "spo2": [220277],
        "glucose": [220621, 225664, 226537, 50931],
        "wbc": [220546, 51301, 51300],
        "hemoglobin": [220228, 51478, 51479, 51244],
        "platelet": [220635, 51214, 51215],
        "creatinine": [220604, 52554, 51082],
        "bun": [220538, 51068, 51069],
        "sodium": [220734, 50983, 50971],
        "potassium": [220640, 51003, 51004],
        "chloride": [220730, 50902, 50903],
        "bicarbonate": [227060, 50882, 50883],
        "hematocrit": [220545, 51480, 51468],
    }


def load_icd_codes() -> Set[str]:
    all_codes = set()
    all_codes.update(SMOKING_ICD_CODES["icd9"])
    all_codes.update(SMOKING_ICD_CODES["icd10"])
    all_codes.update(ALCOHOL_ICD_CODES["icd9"])
    all_codes.update(ALCOHOL_ICD_CODES["icd10"])
    return all_codes


def filter_patients_with_smoking_alcohol() -> pd.DataFrame:
    logger.info("Loading diagnoses data to filter patients with smoking/alcohol codes...")

    target_icd_codes = load_icd_codes()
    logger.info(f"Total target ICD codes: {len(target_icd_codes)}")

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
        usecols=["subject_id", "gender", "anchor_age", "dod"],
    )

    diagnoses["icd_code"] = diagnoses["icd_code"].str.strip()
    smoking_alcohol_dx = diagnoses[diagnoses["icd_code"].isin(target_icd_codes)]

    target_hadm_ids = smoking_alcohol_dx["hadm_id"].unique()
    logger.info(f"Found {len(target_hadm_ids)} admissions with smoking/alcohol codes")

    target_icustays = icustays[icustays["hadm_id"].isin(target_hadm_ids)]
    logger.info(f"Found {len(target_icustays)} ICU stays for these admissions")

    target_icustays = target_icustays.merge(admissions, on=["subject_id", "hadm_id"], how="left")

    target_icustays = target_icustays.merge(patients, on="subject_id", how="left")

    smoking_alcohol_dx_clean = smoking_alcohol_dx[["hadm_id", "icd_code"]].drop_duplicates("hadm_id")
    target_icustays = target_icustays.merge(smoking_alcohol_dx_clean, on="hadm_id", how="left")

    smoking_codes_flat = SMOKING_ICD_CODES["icd9"] + [c for c in SMOKING_ICD_CODES["icd10"] if isinstance(c, str)]
    target_icustays["is_smoking"] = target_icustays["icd_code"].apply(
        lambda x: any(str(c) in smoking_codes_flat for c in [x] if pd.notna(x))
    )

    target_icustays["intime"] = pd.to_datetime(target_icustays["intime"])
    target_icustays["outtime"] = pd.to_datetime(target_icustays["outtime"])

    logger.info(f"Found {len(target_icustays)} ICU stays for patients with smoking/alcohol history")

    return target_icustays


def extract_vitals_for_patients(
    target_stay_ids: Set[int], item_map: Dict[str, List[int]]
) -> pd.DataFrame:
    logger.info("Extracting vitals and labs for target patients...")

    target_items = set()
    for ids in item_map.values():
        target_items.update(ids)

    vitals_list = []
    chunk_size = 5_000_000

    for chunk in pd.read_csv(
        MIMIC_DATA_DIR / "icu" / "chartevents.csv",
        usecols=["stay_id", "charttime", "itemid", "valuenum"],
        chunksize=chunk_size,
        low_memory=False,
    ):
        filtered = chunk[
            (chunk["stay_id"].isin(target_stay_ids)) & (chunk["itemid"].isin(target_items))
        ]
        if not filtered.empty:
            vitals_list.append(filtered)

    if vitals_list:
        vitals_df = pd.concat(vitals_list, ignore_index=True)
        vitals_df["charttime"] = pd.to_datetime(vitals_df["charttime"])
        logger.info(f"Loaded {len(vitals_df)} vital records")
    else:
        vitals_df = pd.DataFrame(
            columns=["stay_id", "charttime", "itemid", "valuenum"]
        )
        logger.info("No vital records found")

    return vitals_df


def compute_global_means(
    vitals_df: pd.DataFrame, item_map: Dict[str, List[int]]
) -> np.ndarray:
    global_mean_vec = np.zeros(len(ALL_FEATURES), dtype=np.float32)

    for feat_idx, feat_name in enumerate(ALL_FEATURES):
        ids = item_map.get(feat_name, [])
        if not ids or vitals_df.empty:
            global_mean_vec[feat_idx] = 0.0
            continue
        feat_vals = vitals_df[vitals_df["itemid"].isin(ids)]["valuenum"].dropna()
        if len(feat_vals) == 0:
            global_mean_vec[feat_idx] = 0.0
        else:
            global_mean_vec[feat_idx] = np.float32(feat_vals.mean())

    return global_mean_vec


def build_longitudinal_data(
    patient_info: pd.DataFrame,
    vitals_df: pd.DataFrame,
    global_mean_vec: np.ndarray,
    item_map: Dict[str, List[int]],
) -> Dict:
    logger.info("Building longitudinal patient sequences...")

    out_outputs = []
    out_outputs_values = []
    out_outputs_mask = []
    out_treatments = []
    out_static = []
    out_patient_ids = []
    out_smoking_status = []

    valid_count = 0
    dropped_coverage = 0

    stay_ids = patient_info["stay_id"].unique()

    for stay_id in stay_ids:
        stay_row = patient_info[patient_info["stay_id"] == stay_id].iloc[0]
        start_time = stay_row["intime"]
        end_time = stay_row["outtime"]

        try:
            grid = pd.date_range(start_time, end_time, freq="H")
        except:
            continue

        if len(grid) < MIN_SEQ_LENGTH:
            continue

        grid = grid[:MAX_SEQ_LENGTH]
        L = len(grid)

        v_mat = np.full((L, len(ALL_FEATURES)), np.nan, dtype=np.float32)

        s_vitals = vitals_df[vitals_df["stay_id"] == stay_id]

        for t_idx, t in enumerate(grid):
            w_start = t
            w_end = t + pd.Timedelta(hours=1)

            v_win = s_vitals[
                (s_vitals["charttime"] >= w_start) & (s_vitals["charttime"] < w_end)
            ]

            if not v_win.empty:
                grp = v_win.groupby("itemid")["valuenum"].mean()
                for feat_idx, feat_name in enumerate(ALL_FEATURES):
                    ids = item_map.get(feat_name, [])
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

        pad_len = MAX_SEQ_LENGTH - L

        v_values_padded = np.pad(
            v_imputed, ((0, pad_len), (0, 0)), "constant", constant_values=0.0
        ).astype(np.float32)
        v_mask_padded = np.pad(
            observed_mask_float, ((0, pad_len), (0, 0)), "constant", constant_values=0.0
        ).astype(np.float32)
        v_padded = np.concatenate([v_values_padded, v_mask_padded], axis=1).astype(
            np.float32
        )
        t_padded = np.pad(
            treatment_vec, ((0, pad_len), (0, 0)), "constant"
        ).astype(np.float32)

        gender_code = 0.0 if stay_row["gender"] == "M" else 1.0
        age = float(stay_row["anchor_age"]) if pd.notna(stay_row["anchor_age"]) else 0.0

        static = np.array([gender_code, age, 0.0], dtype=np.float32)

        out_outputs.append(v_padded)
        out_outputs_values.append(v_values_padded)
        out_outputs_mask.append(v_mask_padded)
        out_treatments.append(t_padded)
        out_static.append(static)
        out_patient_ids.append(str(stay_id))
        out_smoking_status.append(float(stay_row["is_smoking"]))

        valid_count += 1

    logger.info(f"Generated {valid_count} valid patient sequences")
    logger.info(f"Dropped {dropped_coverage} sequences due to low coverage")

    return {
        "outputs": np.stack(out_outputs) if out_outputs else np.array([]),
        "outputs_values": np.stack(out_outputs_values) if out_outputs_values else np.array([]),
        "outputs_mask": np.stack(out_outputs_mask) if out_outputs_mask else np.array([]),
        "treatments": np.stack(out_treatments) if out_treatments else np.array([]),
        "static": np.stack(out_static) if out_static else np.array([]),
        "patient_ids": out_patient_ids,
        "smoking_status": np.array(out_smoking_status) if out_smoking_status else np.array([]),
    }


def create_h5_dataset(
    data: Dict, output_path: Path, test_size: float = 0.2, val_size: float = 0.1
) -> None:
    logger.info("Creating H5 dataset...")

    n_samples = len(data["patient_ids"])
    if n_samples == 0:
        logger.error("No data to save")
        return

    indices = np.arange(n_samples)
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=42
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=val_size / (1 - test_size), random_state=42
    )

    n_train = len(train_idx)
    n_val = len(val_idx)
    n_test = len(test_idx)

    logger.info(f"Split sizes: train={n_train}, val={n_val}, test={n_test}")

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
                data=data["outputs"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "outcomes_values",
                data=data["outputs_values"][split_idx],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "outcomes_mask",
                data=data["outputs_mask"][split_idx],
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
                data=np.array(data["patient_ids"])[split_idx],
            )
            grp.create_dataset(
                "smoking_status",
                data=data["smoking_status"][split_idx],
            )

        meta = f.create_group("meta")
        meta.create_dataset("feature_names", data=ALL_FEATURES)
        meta.create_dataset("vital_names", data=VITAL_FEATURES)
        meta.create_dataset("lab_names", data=LAB_FEATURES)
        meta.create_dataset("static_names", data=STATIC_FEATURES)
        meta.attrs["n_features"] = len(ALL_FEATURES)
        meta.attrs["n_vitals"] = len(VITAL_FEATURES)
        meta.attrs["n_labs"] = len(LAB_FEATURES)
        meta.attrs["n_static"] = len(STATIC_FEATURES)
        meta.attrs["max_seq_length"] = MAX_SEQ_LENGTH

    logger.info(f"Saved H5 dataset to {output_path}")


def main():
    logger.info("Starting MIMIC-IV smoking/alcohol patient data extraction...")

    item_map = get_feature_item_ids()

    patient_info = filter_patients_with_smoking_alcohol()

    target_stay_ids = set(patient_info["stay_id"].unique())

    vitals_df = extract_vitals_for_patients(target_stay_ids, item_map)

    global_mean_vec = compute_global_means(vitals_df, item_map)

    data = build_longitudinal_data(patient_info, vitals_df, global_mean_vec, item_map)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    create_h5_dataset(data, OUTPUT_FILE)

    logger.info("Extraction complete!")

    with h5py.File(OUTPUT_FILE, "r") as f:
        logger.info(f"Output H5 structure:")
        for key in f.keys():
            if key != "meta":
                logger.info(f"  {key}: {f[key].keys()}")


if __name__ == "__main__":
    main()
