"""Map class names to integer labels (0..N-1) and save the mapping.

The order is the order of first appearance in the metadata CSV, which is
alphabetical because create_metadata.py sorts the classes. This order must
match the output index of the trained model and the LABELS list in
uart_demo.py.
"""
import argparse
import json

import pandas as pd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default="data/metadata.csv")
    parser.add_argument("--out", default="data/label_map.json")
    args = parser.parse_args()

    meta = pd.read_csv(args.metadata)
    classes = meta["label"].unique()
    label_map = {name: i for i, name in enumerate(classes)}
    meta["label_id"] = meta["label"].map(label_map)

    print(meta.head())
    print("Classes:", label_map)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
