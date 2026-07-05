from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def convert_to_masld_format(input_path: Path, output_path: Path) -> None:
    logger.info(f"Converting {input_path} to MASLD-compatible format...")

    with h5py.File(input_path, "r") as f_in:
        with h5py.File(output_path, "w") as f_out:
            for split in ["train", "val", "test"]:
                if split not in f_in:
                    continue

                grp_in = f_in[split]
                grp_out = f_out.create_group(split)

                outcomes = grp_in["outcomes_values"][()]
                outcomes_mask = grp_in["outcomes_mask"][()]
                treatments = grp_in["treatments"][()]
                covariates = grp_in["covariates"][()]
                smoking_status = grp_in["smoking_status"][()]

                N, T, n_features = outcomes.shape
                n_treatments = treatments.shape[-1]
                n_static = covariates.shape[-1]

                logger.info(f"  {split}: N={N}, T={T}, features={n_features}, treatments={n_treatments}")

                prev_outputs = np.zeros_like(outcomes)
                prev_outputs[:, 1:, :] = outcomes[:, :-1, :]
                prev_outputs[:, 0, :] = outcomes[:, 0, :]

                prev_treatments = np.zeros_like(treatments)
                prev_treatments[:, 1:, :] = treatments[:, :-1, :]
                prev_treatments[:, 0, :] = treatments[:, 0, :]

                active_entries = (outcomes_mask.sum(axis=-1, keepdims=True) > 0).astype(np.float32)

                sequence_lengths = np.full(N, T, dtype=np.int32)

                target_mask = np.zeros_like(outcomes_mask)
                target_mask[:, :-1, :] = outcomes_mask[:, 1:, :]
                target_mask[:, -1, :] = outcomes_mask[:, -1, :]

                auxiliary_time_delta = np.ones((N, T, 1), dtype=np.float32) * 1.0

                feature_mask_outputs = np.ones_like(outcomes_mask)

                feature_mask_treatments = np.ones_like(treatments)

                prev_output_mask = np.zeros_like(outcomes_mask)
                prev_output_mask[:, 1:, :] = outcomes_mask[:, :-1, :]
                prev_output_mask[:, 0, :] = outcomes_mask[:, 0, :]

                dates = np.zeros((N, T), dtype=np.float32)

                grp_out.create_dataset("prev_outputs", data=prev_outputs.astype(np.float32), compression="gzip")
                grp_out.create_dataset("outputs", data=outcomes.astype(np.float32), compression="gzip")
                grp_out.create_dataset("current_treatments", data=treatments.astype(np.float32), compression="gzip")
                grp_out.create_dataset("prev_treatments", data=prev_treatments.astype(np.float32), compression="gzip")
                grp_out.create_dataset("static_features", data=covariates.astype(np.float32), compression="gzip")
                grp_out.create_dataset("target_mask", data=target_mask.astype(np.float32), compression="gzip")
                grp_out.create_dataset("feature_mask_outputs", data=feature_mask_outputs.astype(np.float32), compression="gzip")
                grp_out.create_dataset("prev_output_mask", data=prev_output_mask.astype(np.float32), compression="gzip")
                grp_out.create_dataset("feature_mask_treatments", data=feature_mask_treatments.astype(np.float32), compression="gzip")
                grp_out.create_dataset("active_entries", data=active_entries.astype(np.float32), compression="gzip")
                grp_out.create_dataset("auxiliary_time_delta", data=auxiliary_time_delta.astype(np.float32), compression="gzip")
                grp_out.create_dataset("sequence_lengths", data=sequence_lengths.astype(np.int32))
                grp_out.create_dataset("dates", data=dates.astype(np.float32))
                grp_out.create_dataset("patient_ids", data=grp_in["patient_ids"][()])

                vitals = np.zeros((N, T, n_features), dtype=np.float32)
                feature_mask_vitals = np.zeros((N, T, n_features), dtype=np.float32)
                grp_out.create_dataset("vitals", data=vitals, compression="gzip")
                grp_out.create_dataset("feature_mask_vitals", data=feature_mask_vitals, compression="gzip")

                smoking_status_expanded = np.zeros((N, T, 1), dtype=np.float32)
                smoking_status_expanded[:, :, 0] = smoking_status[:, np.newaxis]
                grp_out.create_dataset("is_smoking", data=smoking_status_expanded.astype(np.float32), compression="gzip")

            meta_out = f_out.create_group("meta")
            meta_in = f_in["meta"]
            for key in meta_in.keys():
                if hasattr(meta_in[key], "shape"):
                    meta_out.create_dataset(key, data=meta_in[key][()])
                else:
                    meta_out.attrs[key] = meta_in.attrs.get(key, 0)

            meta_out.attrs["smoking_feature_name"] = "is_smoking"
            meta_out.attrs["has_smoking_status"] = 1

    logger.info(f"Converted dataset saved to {output_path}")


def verify_masld_format(h5_path: Path) -> None:
    logger.info(f"Verifying MASLD-compatible dataset at {h5_path}...")

    with h5py.File(h5_path, "r") as f:
        for split in ["train", "val", "test"]:
            if split in f:
                grp = f[split]
                logger.info(f"  {split}:")
                logger.info(f"    prev_outputs: {grp['prev_outputs'].shape}")
                logger.info(f"    outputs: {grp['outputs'].shape}")
                logger.info(f"    current_treatments: {grp['current_treatments'].shape}")
                logger.info(f"    prev_treatments: {grp['prev_treatments'].shape}")
                logger.info(f"    static_features: {grp['static_features'].shape}")
                logger.info(f"    target_mask: {grp['target_mask'].shape}")
                logger.info(f"    is_smoking: {grp['is_smoking'].shape}")

                smoking = grp["is_smoking"][()]
                logger.info(f"    smokers: {(smoking.sum(axis=(1,2)) > 0).sum()} / {smoking.shape[0]}")


def main():
    INPUT_FILE = Path("data/processed/mimic4_with_smoking.h5")
    OUTPUT_FILE = Path("data/processed/mimic4_with_smoking_masld_format.h5")

    convert_to_masld_format(INPUT_FILE, OUTPUT_FILE)

    verify_masld_format(OUTPUT_FILE)

    logger.info("Conversion complete!")


if __name__ == "__main__":
    main()
