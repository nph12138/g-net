from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MIMIC_DATA_DIR = Path("/mnt/sda/nph/data/mimic-iv-3.1")


HYPERTENSION_ICD_CODES = {
    "icd9": [
        "4010", "4011", "4019",
        "40200", "40201", "40210", "40211", "40290", "40291",
        "40300", "40301", "40310", "40311", "40390", "40391",
        "40400", "40401", "40402", "40403", "40410", "40411", "40412", "40413", "40490", "40491", "40492", "40493",
        "4050", "4051", "4059",
        "64200", "64201", "64202", "64203", "64204", "64205", "64206", "64207", "64209",
        "64210", "64211", "64212", "64213", "64214", "64215", "64216", "64217", "64219",
        "64220", "64221", "64222", "64223", "64224", "64229",
        "64230", "64231", "64232", "64233", "64234", "64239",
        "64240", "64241", "64242", "64243", "64244", "64249",
        "64250", "64251", "64252", "64253", "64254", "64259",
        "64260", "64261", "64262", "64263", "64264", "64269",
        "64270", "64271", "64272", "64273", "64274", "64279",
        "4372", "4373",
    ],
    "icd10": [
        "I10", "I11", "I11.0", "I11.9",
        "I12", "I12.0", "I12.9",
        "I13", "I13.0", "I13.1", "I13.10", "I13.11", "I13.2",
        "I15", "I15.0", "I15.1", "I15.2", "I15.8", "I15.9",
        "I16", "I16.0", "I16.1", "I16.9",
        "O10", "O10.0", "O10.0.0", "O10.1", "O10.2", "O10.3", "O10.4", "O10.9",
        "O11", "O11.0", "O11.1", "O11.9",
        "O16",
    ],
}


def get_hypertension_codes_flat() -> set:
    codes = set()
    codes.update(HYPERTENSION_ICD_CODES["icd9"])
    codes.update(HYPERTENSION_ICD_CODES["icd10"])
    return codes


def get_hypertension_status() -> pd.DataFrame:
    logger.info("Loading diagnoses to determine hypertension status...")

    hypertension_codes = get_hypertension_codes_flat()

    diagnoses = pd.read_csv(
        MIMIC_DATA_DIR / "hosp" / "diagnoses_icd.csv",
        dtype={"icd_code": str},
    )

    icustays = pd.read_csv(
        MIMIC_DATA_DIR / "icu" / "icustays.csv",
        usecols=["stay_id", "hadm_id"],
    )

    diagnoses["icd_code"] = diagnoses["icd_code"].str.strip()
    diagnoses["icd_code"] = diagnoses["icd_code"].str.upper()

    hypertension_codes_upper = {c.upper() for c in hypertension_codes}

    diagnoses["is_hypertension"] = diagnoses["icd_code"].isin(hypertension_codes_upper)

    hx_per_hadm = diagnoses.groupby("hadm_id")["is_hypertension"].max()

    icustays = icustays.merge(hx_per_hadm.reset_index(), on="hadm_id", how="left")
    icustays["is_hypertension"] = icustays["is_hypertension"].fillna(False).astype(int)

    n_hx = icustays["is_hypertension"].sum()
    logger.info(f"Found {n_hx} ICU stays with hypertension diagnosis")

    return icustays[["stay_id", "is_hypertension"]]


def add_hypertension_to_dataset(input_path: Path, output_path: Path) -> None:
    logger.info(f"Adding hypertension status to dataset...")

    hx_status = get_hypertension_status()
    hx_map = dict(zip(hx_status["stay_id"], hx_status["is_hypertension"]))

    with h5py.File(input_path, "r") as f_in:
        with h5py.File(output_path, "w") as f_out:
            for split in ["train", "val", "test"]:
                if split not in f_in:
                    continue

                grp_in = f_in[split]
                grp_out = f_out.create_group(split)

                logger.info(f"  Processing {split}...")

                for key in grp_in.keys():
                    if key == "meta":
                        continue
                    grp_out.copy(grp_in[key], key)

                patient_ids = grp_in["patient_ids"][()]
                n_samples = len(patient_ids)

                hypertension_status = np.zeros((n_samples, 1), dtype=np.float32)
                smokers = 0
                hypertensions = 0

                for i, pid in enumerate(patient_ids):
                    try:
                        stay_id = int(pid.decode('utf-8') if isinstance(pid, bytes) else pid)
                    except:
                        stay_id = i

                    if stay_id in hx_map:
                        hypertension_status[i, 0] = hx_map[stay_id]
                        if hx_map[stay_id] == 1:
                            hypertensions += 1
                    else:
                        hypertension_status[i, 0] = 0

                grp_out.create_dataset("is_hypertension", data=hypertension_status)

                smoking_status = grp_in["is_smoking"][()] if "is_smoking" in grp_in else None
                if smoking_status is not None:
                    smokers = int((smoking_status.sum(axis=(1, 2)) > 0).sum())

                logger.info(f"    {split}: {n_samples} samples, {smokers} smokers, {hypertensions} hypertensions")

            meta_out = f_out.create_group("meta")
            for key in f_in["meta"].keys():
                if hasattr(f_in["meta"][key], "shape"):
                    meta_out.create_dataset(key, data=f_in["meta"][key][()])
                else:
                    meta_out.attrs[key] = f_in["meta"].attrs.get(key, 0)

            meta_out.attrs["has_hypertension"] = 1
            meta_out.attrs["has_smoking"] = 1
            meta_out.attrs["hypertension_feature_name"] = "is_hypertension"

    logger.info(f"Saved dataset with hypertension to {output_path}")


def verify_dataset(h5_path: Path) -> None:
    logger.info(f"Verifying dataset at {h5_path}...")

    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                grp = f[split]
                smoking = grp["is_smoking"][()]
                hypertension = grp["is_hypertension"][()]
                logger.info(f"  {split}:")
                logger.info(f"    smokers: {(smoking.sum(axis=(1,2)) > 0).sum()} / {smoking.shape[0]}")
                logger.info(f"    hypertensions: {(hypertension.sum(axis=(1,2)) > 0).sum()} / {hypertension.shape[0]}")


def main():
    INPUT_FILE = Path("data/processed/mimic4_with_smoking_masld_format.h5")
    OUTPUT_FILE = Path("data/processed/mimic4_with_smoking_hypertension_masld_format.h5")

    add_hypertension_to_dataset(INPUT_FILE, OUTPUT_FILE)

    verify_dataset(OUTPUT_FILE)

    logger.info("Done!")


if __name__ == "__main__":
    main()
