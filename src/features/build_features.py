from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def build_features(logs: pd.DataFrame, window: str="5min")->pd.DataFrame:
    logs = logs.copy()
    logs["ts"] = pd.to_datetime(logs["ts"], utc=True)

    logs["tbin"] = logs["ts"].dt.floor(window)

    logs["is_fail"] =(logs["event"]=="LOGIN_FAIL").astype(int)
    logs["is_success"] =(logs["event"] == "LOGIN_SUCCESS").astype(int)

    logs = logs.sort_values(["user", "src_ip","ts"])

    logs["delta_s"] = (logs.groupby(["user","src_ip"])["ts"]
                       .diff()
                       .dt.total_seconds()
                       .fillna(np.nan)
    )

    grp = logs.groupny(["user","src_ip","tbin"], as_index=False)

    feats = grp.agg(
        fail_count=("is_fail","sum"),
        success_count=("is_success","sum"),
        event_count=("event","count"),
        avg_delta_s=("delta_s", "mean"),
        min_delta_s=("delta_s","min")
    )
    feats["fail_rate"] = feats["fail_count"]/feats["event_count"].clip(lower=1)

    if "label" in logs.columns:
        window_label = grp["label"].max.rename(columns={"label":"label"})
        feats = feats.merge(window_label, on=["user", "src_ip","tbin"], how="left")
        feats["label"] = feats["label"].fillna(0).astype(int)
    else:
        feats["label"] = 0

    feats["avg_delta_s"] = feats["avg_delta_s"].fillna(feats["avg_delta_s"].median())
    feats["min_delta_s"] = feats["min_delta_s"].fillna(feats["min_delta_s"].median())

    return feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", type=str, default="data/raw/auth_logs.csv")
    p.add_argument("--out", dest="out_path", type=str, default="data/processed/features.parquet")
    p.add_argument("--window", type=str, default="5min")
    args = p.parse_args()

    in_path = Path(args.in_csv)
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logs = pd.read_csv(in_path)
    feats = build_features(logs, window=args.window)
    feats.to_parquet(out_path, index=False)
    print(f"Wrote {len(feats):,} feature rows -> {out_path}")
    print("Label distribution:")
    print(feats["label"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()