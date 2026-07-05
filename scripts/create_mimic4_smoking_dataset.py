from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIMIC_DATA_DIR = Path("/mnt/sda/nph/data/mimic-iv-3.1")
INPUT_H5 = Path("data/processed/mimic4_extracted.h5")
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


def load_target_icd_codes() -> set:
    all_codes = set()
    all_codes.update(SMOKING_ICD_CODES["icd9"])
    all_codes.update(SMOKING_ICD_CODES["icd10"])
    all_codes.update(ALCOHOL_ICD_CODES["icd9"])
    all_codes.update(ALCOHOL_ICD_CODES["icd10"])
    return all_codes


def get_smoking_status_for_icustays() -> pd.DataFrame:
    logger.info("Loading diagnoses and ICU stays to determine smoking status...")

    target_icd_codes = load_target_icd_codes()

    diagnoses = pd.read_csv(
        MIMIC_DATA_DIR / "hosp" / "diagnoses_icd.csv",
        dtype={"icd_code": str},
    )

    icustays = pd.read_csv(
        MIMIC_DATA_DIR / "icu" / "icustays.csv",
        usecols=["subject_id", "hadm_id", "stay_id"],
    )

    diagnoses["icd_code"] = diagnoses["icd_code"].str.strip()

    target_dx = diagnoses[diagnoses["icd_code"].isin(target_icd_codes)]

    smoking_icd_flat = set(SMOKING_ICD_CODES["icd9"] + SMOKING_ICD_CODES["icd10"])
    target_dx["is_smoking"] = target_dx["icd_code"].isin(smoking_icd_flat)

    smoking_status = target_dx.groupby("hadm_id")["is_smoking"].max().reset_index()

    icustays = icustays.merge(smoking_status, on="hadm_id", how="left")
    icustays["is_smoking"] = icustays["is_smoking"].fillna(False).astype(int)

    logger.info(f"Found {icustays['is_smoking'].sum()} ICU stays with smoking/alcohol codes")

    return icustays[["stay_id", "is_smoking"]]


def load_existing_h5_data(h5_path: Path) -> dict:
    logger.info(f"Loading existing H5 data from {h5_path}...")

    data = {}
    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                data[split] = {
                    "outcomes": f[split]["outcomes"][()],
                    "treatments": f[split]["treatments"][()],
                    "covariates": f[split]["covariates"][()],
                }

    logger.info(f"Loaded data for splits: {list(data.keys())}")
    for split, d in data.items():
        logger.info(f"  {split}: outcomes={d['outcomes'].shape}, treatments={d['treatments'].shape}")

    return data


def create_smoking_dataset(
    existing_data: dict,
    smoking_status_df: pd.DataFrame,
    output_path: Path,
) -> None:
    logger.info("Creating new H5 dataset with smoking status...")

    smoking_map = dict(zip(smoking_status_df["stay_id"], smoking_status_df["is_smoking"]))

    with h5py.File(output_path, "w") as f:
        for split, data in existing_data.items():
            grp = f.create_group(split)

            grp.create_dataset(
                "outcomes",
                data=data["outcomes"],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "treatments",
                data=data["treatments"],
                compression="gzip",
                compression_opts=4,
            )
            grp.create_dataset(
                "covariates",
                data=data["covariates"],
                compression="gzip",
                compression_opts=4,
            )

            n_samples = data["outcomes"].shape[0]
            smoking_status = np.array(
                [smoking_map.get(i, 0) for i in range(n_samples)],
                dtype=np.float32
            )
            grp.create_dataset("smoking_status", data=smoking_status)

            grp.attrs["n_samples"] = n_samples
            logger.info(f"  {split}: {n_samples} samples, {smoking_status.sum():.0f} smokers")

        meta = f.create_group("meta")
        meta.attrs["n_features"] = 25
        meta.attrs["n_treatments"] = 1
        meta.attrs["n_static"] = 3
        meta.attrs["max_seq_length"] = 60
        meta.attrs["smoking_codes"] = str(SMOKING_ICD_CODES)
        meta.attrs["alcohol_codes"] = str(ALCOHOL_ICD_CODES)

    logger.info(f"Saved dataset to {output_path}")


def verify_dataset(h5_path: Path) -> None:
    logger.info(f"Verifying output dataset at {h5_path}...")

    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                grp = f[split]
                outcomes = grp["outcomes"][()]
                smoking = grp["smoking_status"][()]
                logger.info(f"  {split}:")
                logger.info(f"    outcomes shape: {outcomes.shape}")
                logger.info(f"    smoking status: {smoking.sum():.0f} smokers / {len(smoking)} total")


def main():
    logger.info("Starting MIMIC-IV smoking status annotation...")

    smoking_status_df = get_smoking_status_for_icustays()

    existing_data = load_existing_h5_data(INPUT_H5)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    create_smoking_dataset(existing_data, smoking_status_df, OUTPUT_FILE)

    verify_dataset(OUTPUT_FILE)

    logger.info("Done!")


if __name__ == "__main__":
    main()
