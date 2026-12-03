"""Build data/metadata.csv from a folder-per-class audio dataset.

Expected layout:
    <dataset_dir>/<class_name>/<file>.wav

Output columns: file_id, label, file_name
(file_id is assigned in sorted class / file order, so it is reproducible).
"""
import argparse
import os

import pandas as pd


def build_metadata(base_dir: str) -> pd.DataFrame:
    rows = []
    file_id = 0
    for appliance in sorted(os.listdir(base_dir)):
        folder = os.path.join(base_dir, appliance)
        if not os.path.isdir(folder):
            continue
        for name in sorted(os.listdir(folder)):
            if name.endswith(".wav"):
                rows.append({"file_id": file_id, "label": appliance, "file_name": name})
                file_id += 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", help="folder containing one sub-folder per class")
    parser.add_argument("--out", default="data/metadata.csv")
    args = parser.parse_args()

    df = build_metadata(args.dataset_dir)
    df.to_csv(args.out, index=False)
    print(df.head())
    print(f"{len(df)} files, {df['label'].nunique()} classes -> {args.out}")
