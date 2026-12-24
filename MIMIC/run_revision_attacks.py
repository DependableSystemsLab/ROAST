"""Minimal real-data MIMIC attack entrypoint for the revision experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--attack-type", required=True, choices=("URET", "FGSM", "PGD", "CW"))
    parser.add_argument(
        "--patient-manifest",
        help="optional CSV with a patient_id column for a scoped real-patient run",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    selected_patient_ids = None
    if args.patient_manifest:
        manifest = pd.read_csv(args.patient_manifest, dtype={"patient_id": str})
        if "patient_id" not in manifest:
            raise ValueError("patient manifest must contain a patient_id column")
        selected_patient_ids = manifest.patient_id.astype(str).tolist()
    sys.path.insert(0, str(root / "model"))
    from dl_train import DL_models

    DL_models(
        True, True, True, True, True, True, False,
        "Time-series LSTM", 5, True,
        model_name="attn_icu_read",
        train=False,
        output_dir=str((root / args.out_dir).resolve()),
        attack_type_override=args.attack_type,
        selected_patient_ids=selected_patient_ids,
    )


if __name__ == "__main__":
    main()
