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


DIABETES_ICD_CODES = {
    "icd9": [
        "2500", "2501", "2502", "2503", "2504", "2505", "2506", "2507", "2508", "2509",
        "24900", "24901", "24910", "24911", "24920", "24921", "24930", "24931", "24940", "24941",
        "24950", "24951", "24960", "24961", "24970", "24971", "24980", "24981", "24990", "24991",
        "25000", "25001", "25002", "25003", "25010", "25011", "25012", "25013",
        "25020", "25021", "25022", "25023", "25030", "25031", "25032", "25033",
        "25040", "25041", "25042", "25043", "25050", "25051", "25052", "25053",
        "25060", "25061", "25062", "25063", "25070", "25071", "25072", "25073",
        "25080", "25081", "25082", "25083", "25090", "25091", "25092", "25093",
        "3572", "3620", "36201", "36202", "36203", "36204", "36205", "36206", "36207",
        "36641", "64800", "64801", "64802", "64803", "64804",
        "7751", "7756",
    ],
    "icd10": [
        "E10", "E10.0", "E10.1", "E10.1.0", "E10.1.1", "E10.1.2", "E10.1.3", "E10.1.4", "E10.1.5", "E10.1.6", "E10.1.7", "E10.1.8", "E10.1.9",
        "E11", "E11.0", "E11.0.0", "E11.0.1", "E11.0.2", "E11.0.3", "E11.0.4", "E11.0.5", "E11.0.6", "E11.0.7", "E11.0.8", "E11.0.9",
        "E11.1", "E11.1.0", "E11.1.1", "E11.1.2", "E11.1.3", "E11.1.4", "E11.1.5", "E11.1.6", "E11.1.7", "E11.1.8", "E11.1.9",
        "E11.2", "E11.2.0", "E11.2.1", "E11.2.2", "E11.2.3", "E11.2.4", "E11.2.5", "E11.2.6", "E11.2.7", "E11.2.8", "E11.2.9",
        "E11.3", "E11.3.0", "E11.3.1", "E11.3.2", "E11.3.3", "E11.3.4", "E11.3.5", "E11.3.6", "E11.3.7", "E11.3.8", "E11.3.9",
        "E11.4", "E11.4.0", "E11.4.1", "E11.4.2", "E11.4.3", "E11.4.4", "E11.4.5", "E11.4.6", "E11.4.7", "E11.4.8", "E11.4.9",
        "E11.5", "E11.5.0", "E11.5.1", "E11.5.2", "E11.5.3", "E11.5.4", "E11.5.5", "E11.5.6", "E11.5.7", "E11.5.8", "E11.5.9",
        "E11.6", "E11.6.0", "E11.6.1", "E11.6.2", "E11.6.3", "E11.6.4", "E11.6.5", "E11.6.6", "E11.6.7", "E11.6.8", "E11.6.9",
        "E11.7", "E11.7.0", "E11.7.1", "E11.7.2", "E11.7.3", "E11.7.4", "E11.7.5", "E11.7.6", "E11.7.7", "E11.7.8", "E11.7.9",
        "E11.8", "E11.8.0", "E11.8.1", "E11.8.2", "E11.8.3", "E11.8.4", "E11.8.5", "E11.8.6", "E11.8.7", "E11.8.8", "E11.8.9",
        "E11.9", "E11.9.0", "E11.9.1", "E11.9.2", "E11.9.3", "E11.9.4", "E11.9.5", "E11.9.6", "E11.9.7", "E11.9.8", "E11.9.9",
        "E13", "E13.0", "E13.1", "E13.1.0", "E13.1.1", "E13.1.2", "E13.1.3", "E13.1.4", "E13.1.5", "E13.1.6", "E13.1.7", "E13.1.8", "E13.1.9",
        "E13.2", "E13.2.0", "E13.2.1", "E13.2.2", "E13.2.3", "E13.2.4", "E13.2.5", "E13.2.6", "E13.2.7", "E13.2.8", "E13.2.9",
        "O24", "O24.0", "O24.0.0", "O24.0.1", "O24.0.2", "O24.0.3", "O24.0.4", "O24.0.9",
        "O24.1", "O24.1.0", "O24.1.1", "O24.1.2", "O24.1.3", "O24.1.4", "O24.1.9",
        "O24.2", "O24.2.0", "O24.2.1", "O24.2.2", "O24.2.3", "O24.2.4", "O24.2.9",
        "O24.3", "O24.3.0", "O24.3.1", "O24.3.2", "O24.3.3", "O24.3.4", "O24.3.9",
        "O24.4", "O24.4.0", "O24.4.1", "O24.4.2", "O24.4.3", "O24.4.4", "O24.4.9",
        "O24.9", "O24.9.0", "O24.9.1", "O24.9.2", "O24.9.3", "O24.9.4", "O24.9.9",
    ],
}


def get_icd_codes_flat(icd_dict: dict) -> set:
    codes = set()
    codes.update(icd_dict["icd9"])
    codes.update(icd_dict["icd10"])
    return codes


def get_comorbidity_status() -> pd.DataFrame:
    logger.info("Loading diagnoses to determine comorbidity status...")

    hx_codes = get_icd_codes_flat(HYPERTENSION_ICD_CODES)
    dm_codes = get_icd_codes_flat(DIABETES_ICD_CODES)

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

    diagnoses["is_hypertension"] = diagnoses["icd_code"].isin({c.upper() for c in hx_codes})
    diagnoses["is_diabetes"] = diagnoses["icd_code"].isin({c.upper() for c in dm_codes})

    hx_per_hadm = diagnoses.groupby("hadm_id")["is_hypertension"].max()
    dm_per_hadm = diagnoses.groupby("hadm_id")["is_diabetes"].max()

    icustays = icustays.merge(hx_per_hadm.reset_index(), on="hadm_id", how="left")
    icustays = icustays.merge(dm_per_hadm.reset_index(), on="hadm_id", how="left")

    icustays["is_hypertension"] = icustays["is_hypertension"].fillna(False).astype(int)
    icustays["is_diabetes"] = icustays["is_diabetes"].fillna(False).astype(int)

    n_hx = icustays["is_hypertension"].sum()
    n_dm = icustays["is_diabetes"].sum()
    logger.info(f"Found {n_hx} ICU stays with hypertension, {n_dm} with diabetes")

    return icustays[["stay_id", "is_hypertension", "is_diabetes"]]


def add_comorbidities_to_dataset(input_path: Path, output_path: Path) -> None:
    logger.info(f"Adding hypertension and diabetes status to dataset...")

    comorbidity = get_comorbidity_status()
    hx_map = dict(zip(comorbidity["stay_id"], comorbidity["is_hypertension"]))
    dm_map = dict(zip(comorbidity["stay_id"], comorbidity["is_diabetes"]))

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
                diabetes_status = np.zeros((n_samples, 1), dtype=np.float32)

                smokers = 0
                hypertensions = 0
                diabetics = 0

                for i, pid in enumerate(patient_ids):
                    try:
                        stay_id = int(pid.decode('utf-8') if isinstance(pid, bytes) else pid)
                    except:
                        stay_id = i

                    if stay_id in hx_map:
                        hypertension_status[i, 0] = hx_map[stay_id]
                        if hx_map[stay_id] == 1:
                            hypertensions += 1

                    if stay_id in dm_map:
                        diabetes_status[i, 0] = dm_map[stay_id]
                        if dm_map[stay_id] == 1:
                            diabetics += 1

                grp_out.create_dataset("is_hypertension", data=hypertension_status)
                grp_out.create_dataset("is_diabetes", data=diabetes_status)

                smoking_status = grp_in["is_smoking"][()] if "is_smoking" in grp_in else None
                if smoking_status is not None:
                    smokers = int((smoking_status.sum(axis=(1, 2)) > 0).sum())

                logger.info(f"    {split}: {n_samples} samples, {smokers} smokers, {hypertensions} hypertensions, {diabetics} diabetics")

            meta_out = f_out.create_group("meta")
            for key in f_in["meta"].keys():
                if hasattr(f_in["meta"][key], "shape"):
                    meta_out.create_dataset(key, data=f_in["meta"][key][()])
                else:
                    meta_out.attrs[key] = f_in["meta"].attrs.get(key, 0)

            meta_out.attrs["has_hypertension"] = 1
            meta_out.attrs["has_diabetes"] = 1
            meta_out.attrs["has_smoking"] = 1

    logger.info(f"Saved dataset with comorbidities to {output_path}")


def verify_dataset(h5_path: Path) -> None:
    logger.info(f"Verifying dataset at {h5_path}...")

    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                grp = f[split]
                smoking = grp["is_smoking"][()]
                hypertension = grp["is_hypertension"][()]
                diabetes = grp["is_diabetes"][()]
                logger.info(f"  {split}:")
                logger.info(f"    smokers: {(smoking.sum(axis=(1,2)) > 0).sum()} / {smoking.shape[0]}")
                logger.info(f"    hypertensions: {(hypertension.sum(axis=(1,2)) > 0).sum()} / {hypertension.shape[0]}")
                logger.info(f"    diabetics: {(diabetes.sum(axis=(1,2)) > 0).sum()} / {diabetes.shape[0]}")


def main():
    INPUT_FILE = Path("data/processed/mimic4_with_smoking_masld_format.h5")
    OUTPUT_FILE = Path("data/processed/mimic4_with_comorbidities_masld_format.h5")

    add_comorbidities_to_dataset(INPUT_FILE, OUTPUT_FILE)

    verify_dataset(OUTPUT_FILE)

    logger.info("Done!")


if __name__ == "__main__":
    main()
