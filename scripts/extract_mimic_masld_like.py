from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MIMIC_ROOT = Path("/mnt/sda/nph/data/mimic-iv-3.1")
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "mimic"


STATE_FEATURES = [
    "FIB-4",
    "AST_test",
    "ALT_test",
    "PLT#_test",
    "GGT_test",
    "ALP_test",
    "TBIL_test",
    "ALB_test",
    "bmi",
    "Glu_test",
    "TG_test",
    "HDL-C_test",
    "LDL-C_test",
    "TC_test",
]

STATIC_FEATURES = ["gender", "baseline_age"]

LAB_ITEMIDS = {
    "AST_test": [50878],
    "ALT_test": [50861, 53084],
    "PLT#_test": [51265, 53189],
    "GGT_test": [50927, 53093],
    "ALP_test": [50863, 53086],
    "TBIL_test": [50885, 53089],
    "ALB_test": [50862, 53085],
    "Glu_test": [50931, 52569],
    "TG_test": [51000],
    "HDL-C_test": [50904],
    "LDL-C_test": [50905, 50906],
    "TC_test": [50907],
}

CORE_LIVER_FEATURES = [
    "AST_test",
    "ALT_test",
    "PLT#_test",
    "ALP_test",
    "TBIL_test",
    "ALB_test",
]


@dataclass(frozen=True)
class TimeConfig:
    bin_hours: int
    num_steps: int

    @property
    def stem(self) -> str:
        return f"{self.bin_hours}h_{self.num_steps}step"

    @property
    def max_hours(self) -> int:
        return self.bin_hours * self.num_steps


def parse_time_config(value: str) -> TimeConfig:
    try:
        bin_hours_str, num_steps_str = value.split(":", 1)
        return TimeConfig(bin_hours=int(bin_hours_str), num_steps=int(num_steps_str))
    except Exception as exc:
        raise argparse.ArgumentTypeError("configs must look like BIN_HOURS:NUM_STEPS, e.g. 24:5") from exc


def h5_string_array(values: list[str]) -> np.ndarray:
    return np.asarray(values, dtype=h5py.string_dtype(encoding="utf-8"))


def load_admissions(mimic_root: Path) -> pd.DataFrame:
    admissions = pd.read_csv(
        mimic_root / "hosp" / "admissions.csv",
        usecols=["subject_id", "hadm_id", "admittime", "dischtime", "race", "hospital_expire_flag"],
    )
    patients = pd.read_csv(
        mimic_root / "hosp" / "patients.csv",
        usecols=["subject_id", "gender", "anchor_age"],
    )
    admissions = admissions.merge(patients, on="subject_id", how="inner")
    admissions = admissions[admissions["anchor_age"] >= 18].copy()
    admissions["admittime"] = pd.to_datetime(admissions["admittime"])
    admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
    admissions["los_hours"] = (admissions["dischtime"] - admissions["admittime"]).dt.total_seconds() / 3600.0
    admissions["gender_code"] = admissions["gender"].map({"F": 0.0, "M": 1.0}).astype("float32")
    admissions = admissions.dropna(subset=["hadm_id", "subject_id", "admittime"])
    admissions["hadm_id"] = admissions["hadm_id"].astype("int64")
    admissions["subject_id"] = admissions["subject_id"].astype("int64")
    return admissions


def load_subject_bmi(mimic_root: Path) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(
        mimic_root / "hosp" / "omr.csv",
        usecols=["subject_id", "result_name", "result_value"],
        chunksize=1_000_000,
    ):
        mask = chunk["result_name"].isin(["BMI", "BMI (kg/m2)"])
        if not mask.any():
            continue
        bmi = chunk.loc[mask, ["subject_id", "result_value"]].copy()
        bmi["bmi"] = pd.to_numeric(bmi["result_value"], errors="coerce")
        bmi = bmi.dropna(subset=["bmi"])
        bmi = bmi[(bmi["bmi"] >= 10) & (bmi["bmi"] <= 100)]
        if not bmi.empty:
            chunks.append(bmi[["subject_id", "bmi"]])
    if not chunks:
        return pd.DataFrame(columns=["subject_id", "bmi"])
    bmi_all = pd.concat(chunks, ignore_index=True)
    return bmi_all.groupby("subject_id", as_index=False)["bmi"].median()


def extract_lab_rows(mimic_root: Path, admissions: pd.DataFrame, max_hours: int, chunksize: int) -> pd.DataFrame:
    item_to_feature = {itemid: feature for feature, itemids in LAB_ITEMIDS.items() for itemid in itemids}
    selected_itemids = set(item_to_feature)
    adm_info = admissions.set_index("hadm_id")[["subject_id", "admittime"]]
    rows = []
    kept = 0
    for idx, chunk in enumerate(
        pd.read_csv(
            mimic_root / "hosp" / "labevents.csv",
            usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum"],
            chunksize=chunksize,
        ),
        start=1,
    ):
        chunk = chunk[chunk["itemid"].isin(selected_itemids)]
        chunk = chunk.dropna(subset=["hadm_id", "charttime", "valuenum"])
        if chunk.empty:
            continue
        chunk["hadm_id"] = chunk["hadm_id"].astype("int64")
        chunk = chunk.merge(adm_info, left_on="hadm_id", right_index=True, how="inner", suffixes=("", "_adm"))
        if chunk.empty:
            continue
        chunk["charttime"] = pd.to_datetime(chunk["charttime"])
        hours = (chunk["charttime"] - chunk["admittime"]).dt.total_seconds() / 3600.0
        chunk = chunk[(hours >= 0) & (hours < max_hours)].copy()
        if chunk.empty:
            continue
        chunk["hour"] = hours.loc[chunk.index].to_numpy(dtype="float32")
        chunk["feature"] = chunk["itemid"].map(item_to_feature)
        chunk = chunk[["subject_id", "hadm_id", "hour", "feature", "valuenum"]]
        rows.append(chunk)
        kept += len(chunk)
        if idx % 10 == 0:
            print(f"labevents chunks={idx} kept_rows={kept}", flush=True)
    if not rows:
        return pd.DataFrame(columns=["subject_id", "hadm_id", "hour", "feature", "valuenum"])
    return pd.concat(rows, ignore_index=True)


def train_val_test_subject_split(subject_ids: np.ndarray, seed: int) -> dict[str, set[int]]:
    rng = np.random.default_rng(seed)
    subjects = np.asarray(sorted(set(int(x) for x in subject_ids)))
    rng.shuffle(subjects)
    n = len(subjects)
    n_train = int(round(n * 0.70))
    n_val = int(round(n * 0.15))
    train = set(int(x) for x in subjects[:n_train])
    val = set(int(x) for x in subjects[n_train : n_train + n_val])
    test = set(int(x) for x in subjects[n_train + n_val :])
    return {"train": train, "val": val, "test": test}


def build_arrays_for_config(
    *,
    config: TimeConfig,
    lab_rows: pd.DataFrame,
    admissions: pd.DataFrame,
    bmi_by_subject: pd.DataFrame,
    min_core_features_per_bin: int,
    min_core_bins: int | None,
    seed: int,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object], pd.DataFrame, pd.DataFrame]:
    feature_index = {name: idx for idx, name in enumerate(STATE_FEATURES)}
    lab_rows = lab_rows[lab_rows["hour"] < config.max_hours].copy()
    lab_rows["time_bin"] = (lab_rows["hour"].to_numpy() // config.bin_hours).astype("int16")
    lab_rows = lab_rows[(lab_rows["time_bin"] >= 0) & (lab_rows["time_bin"] < config.num_steps)]

    agg = (
        lab_rows.groupby(["hadm_id", "time_bin", "feature"], as_index=False)["valuenum"]
        .median()
        .rename(columns={"valuenum": "value"})
    )
    candidate_hadm = np.asarray(sorted(agg["hadm_id"].unique()), dtype=np.int64)
    hadm_to_row = {int(hadm_id): row for row, hadm_id in enumerate(candidate_hadm)}
    n = len(candidate_hadm)
    d = len(STATE_FEATURES)
    values = np.zeros((n, config.num_steps, d), dtype="float32")
    masks = np.zeros((n, config.num_steps, d), dtype="float32")

    for row in agg.itertuples(index=False):
        feat_idx = feature_index[row.feature]
        out_row = hadm_to_row[int(row.hadm_id)]
        value = float(row.value)
        if np.isfinite(value):
            values[out_row, int(row.time_bin), feat_idx] = value
            masks[out_row, int(row.time_bin), feat_idx] = 1.0

    ast_idx = feature_index["AST_test"]
    alt_idx = feature_index["ALT_test"]
    plt_idx = feature_index["PLT#_test"]
    fib4_idx = feature_index["FIB-4"]

    adm_subset = admissions.set_index("hadm_id").loc[candidate_hadm].reset_index()
    ages = adm_subset["anchor_age"].to_numpy(dtype="float32")
    ast = values[:, :, ast_idx]
    alt = values[:, :, alt_idx]
    plt = values[:, :, plt_idx]
    fib4_ok = (
        (masks[:, :, ast_idx] > 0)
        & (masks[:, :, alt_idx] > 0)
        & (masks[:, :, plt_idx] > 0)
        & (alt > 0)
        & (plt > 0)
    )
    fib4 = np.zeros_like(ast, dtype="float32")
    fib4[fib4_ok] = (ages[:, None] * ast)[fib4_ok] / (plt[fib4_ok] * np.sqrt(alt[fib4_ok]))
    values[:, :, fib4_idx] = fib4
    masks[:, :, fib4_idx] = fib4_ok.astype("float32")

    adm_subset = adm_subset.merge(bmi_by_subject, on="subject_id", how="left")
    bmi_idx = feature_index["bmi"]
    bmi = adm_subset["bmi"].to_numpy(dtype="float32")
    bmi_ok = np.isfinite(bmi)
    values[bmi_ok, :, bmi_idx] = bmi[bmi_ok, None]
    masks[bmi_ok, :, bmi_idx] = 1.0

    measured_feature_indices = [
        feature_index[name] for name in LAB_ITEMIDS.keys()
    ]
    core_indices = [feature_index[name] for name in CORE_LIVER_FEATURES]
    any_lab_by_bin = masks[:, :, measured_feature_indices].sum(axis=-1) >= 1
    core_count_by_bin = masks[:, :, core_indices].sum(axis=-1)
    if min_core_bins is None:
        min_core_bins = min(config.num_steps, 4)
    include = any_lab_by_bin.all(axis=1) & ((core_count_by_bin >= min_core_features_per_bin).sum(axis=1) >= min_core_bins)

    values = values[include]
    masks = masks[include]
    adm_subset = adm_subset.loc[include].reset_index(drop=True)
    active_entries = (masks[:, :, measured_feature_indices].sum(axis=-1, keepdims=True) > 0).astype("float32")
    sequence_lengths = active_entries.sum(axis=1).squeeze(-1).astype("int32")

    static = np.stack(
        [
            adm_subset["gender_code"].to_numpy(dtype="float32"),
            adm_subset["anchor_age"].to_numpy(dtype="float32"),
        ],
        axis=1,
    )

    subject_splits = train_val_test_subject_split(adm_subset["subject_id"].to_numpy(), seed)
    split_payload: dict[str, dict[str, np.ndarray]] = {}
    split_rows = []
    for split, subjects in subject_splits.items():
        split_mask = adm_subset["subject_id"].isin(subjects).to_numpy()
        split_values = values[split_mask]
        split_masks = masks[split_mask]
        split_active = active_entries[split_mask]
        split_static = static[split_mask]
        split_adm = adm_subset.loc[split_mask].reset_index(drop=True)
        patient_ids = np.asarray(
            [f"subject_{int(s)}_hadm_{int(h)}" for s, h in zip(split_adm["subject_id"], split_adm["hadm_id"])],
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        split_payload[split] = {
            "prev_outputs": split_values,
            "outputs": split_values.copy(),
            "prev_output_mask": split_masks,
            "target_mask": split_masks.copy(),
            "feature_mask_outputs": split_masks.copy(),
            "active_entries": split_active,
            "sequence_lengths": sequence_lengths[split_mask],
            "static_features": split_static,
            "patient_ids": patient_ids,
            "dates": np.tile(np.arange(config.num_steps, dtype="float32"), (split_values.shape[0], 1)),
            "auxiliary_time_delta": np.ones((split_values.shape[0], config.num_steps, 1), dtype="float32"),
            "current_treatments": np.zeros((split_values.shape[0], config.num_steps, 1), dtype="float32"),
            "prev_treatments": np.zeros((split_values.shape[0], config.num_steps, 1), dtype="float32"),
            "feature_mask_treatments": np.zeros((split_values.shape[0], config.num_steps, 1), dtype="float32"),
            "vitals": np.zeros((split_values.shape[0], config.num_steps, 0), dtype="float32"),
            "feature_mask_vitals": np.zeros((split_values.shape[0], config.num_steps, 0), dtype="float32"),
            "subject_ids": split_adm["subject_id"].to_numpy(dtype="int64"),
            "hadm_ids": split_adm["hadm_id"].to_numpy(dtype="int64"),
        }
        split_rows.append(
            {
                "split": split,
                "subjects": int(split_adm["subject_id"].nunique()),
                "admissions": int(len(split_adm)),
                "hospital_mortality": float(split_adm["hospital_expire_flag"].mean()) if len(split_adm) else np.nan,
                "age_mean": float(split_adm["anchor_age"].mean()) if len(split_adm) else np.nan,
                "bmi_observed_admissions": int(split_adm["bmi"].notna().sum()),
            }
        )

    feature_qc_rows = []
    for feat_idx, feature in enumerate(STATE_FEATURES):
        obs = masks[:, :, feat_idx] > 0
        vals = values[:, :, feat_idx][obs]
        feature_qc_rows.append(
            {
                "feature": feature,
                "observed_values": int(obs.sum()),
                "observed_admissions": int(obs.any(axis=1).sum()),
                "missing_fraction": float(1.0 - obs.mean()),
                "median": float(np.median(vals)) if vals.size else np.nan,
                "iqr_25": float(np.percentile(vals, 25)) if vals.size else np.nan,
                "iqr_75": float(np.percentile(vals, 75)) if vals.size else np.nan,
            }
        )

    time_qc_rows = []
    lipid_indices = [feature_index[name] for name in ["TG_test", "HDL-C_test", "LDL-C_test", "TC_test"]]
    for t in range(config.num_steps):
        time_qc_rows.append(
            {
                "time_bin": t,
                "bin_start_hours": t * config.bin_hours,
                "bin_end_hours": (t + 1) * config.bin_hours,
                "admissions_any_lab": int(any_lab_by_bin[include, t].sum()),
                "admissions_fib4": int(masks[:, t, fib4_idx].sum()),
                "admissions_core_3plus": int((masks[:, t, core_indices].sum(axis=-1) >= 3).sum()),
                "admissions_any_lipid": int((masks[:, t, lipid_indices].sum(axis=-1) > 0).sum()),
            }
        )

    summary = {
        "bin_hours": config.bin_hours,
        "num_steps": config.num_steps,
        "max_hours": config.max_hours,
        "state_features": STATE_FEATURES,
        "static_features": STATIC_FEATURES,
        "candidate_admissions_with_any_selected_lab": int(len(candidate_hadm)),
        "included_admissions": int(values.shape[0]),
        "included_subjects": int(adm_subset["subject_id"].nunique()),
        "min_core_features_per_bin": int(min_core_features_per_bin),
        "min_core_bins": int(min_core_bins),
        "splits": split_rows,
        "omitted_features": ["waistline"],
    }
    return split_payload, summary, pd.DataFrame(feature_qc_rows), pd.DataFrame(time_qc_rows)


def write_h5(path: Path, payload: dict[str, dict[str, np.ndarray]], summary: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        meta = h5.create_group("meta")
        meta.create_dataset("feature_names", data=h5_string_array(STATE_FEATURES))
        meta.create_dataset("state_feature_names", data=h5_string_array(STATE_FEATURES))
        meta.create_dataset("static_names", data=h5_string_array(STATIC_FEATURES))
        meta.create_dataset("static_feature_names", data=h5_string_array(STATIC_FEATURES))
        meta.create_dataset("omitted_feature_names", data=h5_string_array(["waistline"]))
        meta.create_dataset("time_bin_hours", data=np.asarray(summary["bin_hours"], dtype="int32"))
        meta.create_dataset("num_steps", data=np.asarray(summary["num_steps"], dtype="int32"))
        meta.create_dataset("itemid_mapping_json", data=json.dumps(LAB_ITEMIDS, sort_keys=True))
        meta.attrs["dataset_name"] = "mimic_masld_like"
        meta.attrs["task"] = "transition_next_visit_prediction"
        meta.attrs["fib4_rule"] = "same-bin age*AST/(platelet*sqrt(ALT))"
        meta.attrs["bmi_rule"] = "subject-level median OMR BMI repeated across time bins"
        meta.attrs["waistline"] = "not available in MIMIC-IV; omitted from shared panel"

        for split, data in payload.items():
            grp = h5.create_group(split)
            for key, value in data.items():
                if key == "patient_ids":
                    grp.create_dataset(key, data=value)
                elif value.dtype.kind in {"U", "O"}:
                    grp.create_dataset(key, data=value.astype(h5py.string_dtype(encoding="utf-8")))
                else:
                    compression = "gzip" if value.ndim >= 2 and value.size > 0 else None
                    grp.create_dataset(key, data=value, compression=compression)


def write_readme(output_dir: Path) -> None:
    readme = """# MIMIC MASLD-like datasets

This directory stores MIMIC-IV datasets extracted from the raw files under
`/mnt/sda/nph/data/mimic-iv-3.1` and formatted for the project's transition
next-visit prediction loaders.

Generated files follow the naming pattern:

```text
mimic_masld_like_<BIN>h_<STEPS>step.h5
mimic_masld_like_<BIN>h_<STEPS>step.summary.json
mimic_masld_like_<BIN>h_<STEPS>step.feature_qc.csv
mimic_masld_like_<BIN>h_<STEPS>step.timebin_qc.csv
```

The shared state panel omits waistline because it is not reliably available in
MIMIC-IV. FIB-4 is derived within each time bin from age, AST, ALT, and platelet
when all required components are observed. BMI is extracted from OMR and stored
as a slow/static state repeated across bins when available.

Primary paper setting:

```text
24h x 5 steps: day1, day2, day3, day4 -> day5
```

Regenerate:

```bash
python scripts/extract_mimic_masld_like.py --configs 24:5 12:5 48:3
```
"""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MASLD-like liver-metabolic trajectories from raw MIMIC-IV.")
    parser.add_argument("--mimic-root", type=Path, default=DEFAULT_MIMIC_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--configs", type=parse_time_config, nargs="+", default=[TimeConfig(24, 5)])
    parser.add_argument("--chunksize", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-core-features-per-bin", type=int, default=3)
    parser.add_argument("--min-core-bins", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_readme(args.output_dir)

    print("Loading admissions and patients...", flush=True)
    admissions = load_admissions(args.mimic_root)
    print(f"Adult admissions: {len(admissions):,}", flush=True)

    print("Loading BMI from OMR...", flush=True)
    bmi_by_subject = load_subject_bmi(args.mimic_root)
    print(f"Subjects with BMI: {len(bmi_by_subject):,}", flush=True)

    max_hours = max(cfg.max_hours for cfg in args.configs)
    print(f"Extracting selected labevents within first {max_hours} hours...", flush=True)
    lab_rows = extract_lab_rows(args.mimic_root, admissions, max_hours=max_hours, chunksize=args.chunksize)
    print(f"Selected lab rows: {len(lab_rows):,}", flush=True)

    manifest = []
    for cfg in args.configs:
        print(f"Building {cfg.stem} dataset...", flush=True)
        payload, summary, feature_qc, time_qc = build_arrays_for_config(
            config=cfg,
            lab_rows=lab_rows,
            admissions=admissions,
            bmi_by_subject=bmi_by_subject,
            min_core_features_per_bin=args.min_core_features_per_bin,
            min_core_bins=args.min_core_bins,
            seed=args.seed,
        )
        out_prefix = args.output_dir / f"mimic_masld_like_{cfg.stem}"
        h5_path = out_prefix.with_suffix(".h5")
        write_h5(h5_path, payload, summary)
        feature_qc.to_csv(out_prefix.with_suffix(".feature_qc.csv"), index=False)
        time_qc.to_csv(out_prefix.with_suffix(".timebin_qc.csv"), index=False)
        with out_prefix.with_suffix(".summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        manifest.append({"config": cfg.stem, "h5": str(h5_path), **summary})
        print(f"Saved {h5_path}", flush=True)

    with (args.output_dir / "mimic_masld_like_manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
