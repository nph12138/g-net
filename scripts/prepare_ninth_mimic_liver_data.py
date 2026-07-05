from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_H5 = PROJECT_ROOT / "data" / "mimic" / "mimic_masld_like_24h_5step.h5"
DEFAULT_FLAGS = PROJECT_ROOT / "results" / "mimic" / "subgroup_design" / "mimic_24h5step_cohort_with_subgroup_flags.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "mimic" / "ninth_non_icu_liver"

CORE_FEATURES = [
    "FIB-4",
    "AST_test",
    "ALT_test",
    "PLT#_test",
    "ALP_test",
    "TBIL_test",
    "ALB_test",
    "bmi",
    "Glu_test",
]

CLINICAL_STATIC_COLUMNS = [
    "fatty_liver_nash",
    "cirrhosis_portal_failure",
    "viral_hepatitis",
    "alcohol_liver",
    "diabetes",
    "obesity_dx",
    "ckd",
    "heart_failure",
    "sepsis",
    "aki",
]


def decode(values) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values]


def write_str_array(group, name: str, values: list[str]) -> None:
    dtype = h5py.string_dtype(encoding="utf-8")
    group.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def split_admission_type(value: object) -> str:
    text = str(value).strip().lower()
    if "elective" in text:
        return "admission_type_elective"
    if "urgent" in text:
        return "admission_type_urgent"
    if "observ" in text:
        return "admission_type_observation"
    if "emer" in text:
        return "admission_type_emergency"
    if "direct" in text:
        return "admission_type_direct"
    return "admission_type_other"


def clinical_static_frame(flags: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = pd.DataFrame(index=flags.index)
    for col in CLINICAL_STATIC_COLUMNS:
        out[col] = flags[col].astype(bool).astype("float32")
    admission_type = flags["admission_type"].map(split_admission_type)
    admission_cols = [
        "admission_type_emergency",
        "admission_type_urgent",
        "admission_type_elective",
        "admission_type_observation",
        "admission_type_direct",
        "admission_type_other",
    ]
    for col in admission_cols:
        out[col] = (admission_type == col).astype("float32")
    return out, list(out.columns)


def copy_meta(src: h5py.File, dst: h5py.File, feature_names: list[str], static_names: list[str]) -> None:
    meta = dst.create_group("meta")
    write_str_array(meta, "feature_names", feature_names)
    write_str_array(meta, "state_feature_names", feature_names)
    write_str_array(meta, "static_feature_names", static_names)
    write_str_array(meta, "static_names", static_names)
    for key in ["time_bin_hours", "num_steps"]:
        if f"meta/{key}" in src:
            meta.create_dataset(key, data=src[f"meta/{key}"][()])
    omitted = [name for name in decode(src["meta/feature_names"][()]) if name not in feature_names]
    write_str_array(meta, "omitted_feature_names", omitted)
    if "meta/itemid_mapping_json" in src:
        meta.create_dataset("itemid_mapping_json", data=src["meta/itemid_mapping_json"][()])


def subset_h5(
    *,
    source_h5: Path,
    flags: pd.DataFrame,
    output_path: Path,
    feature_names: list[str],
    augment_static: bool,
) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    flags_by_hadm = flags.set_index("hadm_id")
    included_hadm = set(flags.loc[flags["liver_broad"] & ~flags["icu_admission"], "hadm_id"].astype(int))

    with h5py.File(source_h5, "r") as src:
        source_features = decode(src["meta/feature_names"][()])
        source_static = decode(src["meta/static_feature_names"][()] if "meta/static_feature_names" in src else src["meta/static_names"][()])
        feature_idx = [source_features.index(name) for name in feature_names]
        extra_static, extra_static_names = clinical_static_frame(flags)
        extra_static.index = flags["hadm_id"].astype("int64")
        static_names = source_static + extra_static_names if augment_static else source_static

        if output_path.exists():
            output_path.unlink()
        split_summary = []
        with h5py.File(output_path, "w") as dst:
            copy_meta(src, dst, feature_names, static_names)
            for split in ["train", "val", "test"]:
                sg = src[split]
                hadm = sg["hadm_ids"][()].astype("int64")
                keep = np.asarray([int(x) in included_hadm for x in hadm], dtype=bool)
                g = dst.create_group(split)

                for key in ["outputs", "prev_outputs", "feature_mask_outputs", "target_mask", "prev_output_mask"]:
                    g.create_dataset(key, data=sg[key][()][keep][:, :, feature_idx].astype("float32"))

                for key in [
                    "active_entries",
                    "sequence_lengths",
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
                        g.create_dataset(key, data=sg[key][()][keep])

                static = sg["static_features"][()][keep].astype("float32")
                if augment_static:
                    split_hadm = hadm[keep]
                    add = extra_static.loc[split_hadm].to_numpy(dtype="float32")
                    static = np.concatenate([static, add], axis=1)
                g.create_dataset("static_features", data=static.astype("float32"))

                if "patient_ids" in sg:
                    write_str_array(g, "patient_ids", [x for x, m in zip(decode(sg["patient_ids"][()]), keep) if m])

                kept_hadm = hadm[keep]
                split_summary.append(
                    {
                        "split": split,
                        "admissions": int(len(kept_hadm)),
                        "subjects": int(pd.Series(sg["subject_ids"][()][keep]).nunique()),
                    }
                )

    return {
        "output_path": str(output_path),
        "features": feature_names,
        "static_names": static_names,
        "splits": split_summary,
    }


def feature_qc(path: Path) -> pd.DataFrame:
    rows = []
    with h5py.File(path, "r") as h5:
        features = decode(h5["meta/feature_names"][()])
        for split in ["train", "val", "test"]:
            mask = h5[f"{split}/feature_mask_outputs"][()]
            for idx, feature in enumerate(features):
                rows.append(
                    {
                        "split": split,
                        "feature": feature,
                        "observed_values": int(mask[:, :, idx].sum()),
                        "observed_admissions": int((mask[:, :, idx].sum(axis=1) > 0).sum()),
                        "missing_fraction": float(1.0 - mask[:, :, idx].mean()),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-h5", type=Path, default=DEFAULT_SOURCE_H5)
    parser.add_argument("--flags", type=Path, default=DEFAULT_FLAGS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    flags = pd.read_csv(args.flags)
    flags["liver_broad"] = flags["liver_broad"].astype(bool)
    flags["icu_admission"] = flags["icu_admission"].astype(bool)

    summaries = []
    core_path = args.output_dir / "mimic_non_icu_liver_core_24h_5step.h5"
    clinical_path = args.output_dir / "mimic_non_icu_liver_core_clinical_static_24h_5step.h5"
    extended_path = args.output_dir / "mimic_non_icu_liver_extended_24h_5step.h5"

    with h5py.File(args.source_h5, "r") as src:
        extended_features = decode(src["meta/feature_names"][()])

    for path, features, augment in [
        (core_path, CORE_FEATURES, False),
        (clinical_path, CORE_FEATURES, True),
        (extended_path, extended_features, False),
    ]:
        summary = subset_h5(
            source_h5=args.source_h5,
            flags=flags,
            output_path=path,
            feature_names=features,
            augment_static=augment,
        )
        summaries.append(summary)
        feature_qc(path).to_csv(path.with_suffix(".feature_qc.csv"), index=False)

    (args.output_dir / "ninth_mimic_liver_data_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"Saved ninth MIMIC liver datasets to {args.output_dir}")


if __name__ == "__main__":
    main()
