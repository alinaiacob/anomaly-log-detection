from __future__ import annotations


import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve

FEATURE_COLS = [
    "fail_count",
    "success_count",
    "event_count",
    "fail_rate",
    "avg_delta_s",
    "min_delta_s",
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", type=str, default="data/processed/features.parquet")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_normal_frac", type=float, default=0.6)
    p.add_argument("--topk", type=int, default=50)
    args = p.parse_args()

    path = Path(args.in_path)
    df = pd.read_parquet(path)

    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    #time based split
    df = df.sort_values("tbin").reset_index(drop=True)

    normal = df[df["label"]==0].copy()

    split_idx = int(len(normal)*args.train_normal_frac)
    train = normal.iloc[:split_idx].copy()

    test = df.copy()

    X_train = train[FEATURE_COLS].astype(float).values
    X_test = test[FEATURE_COLS].astype(float).values
    y_test = test["label"].astype(int).values

    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=args.seed,
        n_jobs=-1
    )
    model.fit(X_train)
    normality = model.score_samples(X_test)
    anomaly_score = -normality

    test = test.copy()
    test["anomaly_score"] = anomaly_score

    pr_auc = average_precision_score(y_test, anomaly_score)
    print(f"PR_AUC: {pr_auc:.4f}")

    topk = int(args.topk)
    top = test.sort_values("anomaly_score", ascending=False).head(topk)
    recall_at_k = top["label"].sum()/max(1, test["label"].sum())
    precision_at_k =top["label"].mean()
    print(f"Top-{topk} precision: {precision_at_k:.3f} | recall: {recall_at_k:.3f}")
    print(f"Total anomalies in test: {int(test['label'].sum())} / {len(test)}")

    # Show top alerts
    cols = ["tbin", "user", "src_ip", "fail_count", "success_count", "fail_rate", "avg_delta_s", "anomaly_score",
            "label"]
    print("\nTop alerts:")
    print(top[cols].to_string(index=False))

    # Optional: dump top alerts to file
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True, parents=True)
    top.to_csv(out_dir / "top_alerts.csv", index=False)
    print(f"\nWrote reports/top_alerts.csv")


if __name__ == "__main__":
    main()