#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, re, json, argparse
import pandas as pd
import matplotlib.pyplot as plt

def parse_classification_report_text(txt: str) -> pd.DataFrame:
    """
    Parse sklearn classification_report (text) into a DataFrame:
    columns = [precision, recall, f1-score, support]
    rows    = class names + macro avg + weighted avg (micro avg if present)
    """
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    # rows look like: "ClassName   0.91   0.88   0.89   123"
    pattern = re.compile(r"^(?P<label>.+?)\s+(?P<precision>\d*\.\d+|0|\d)\s+(?P<recall>\d*\.\d+|0|\d)\s+(?P<f1>\d*\.\d+|0|\d)\s+(?P<support>\d+)$")

    rows = []
    for ln in lines:
        m = pattern.match(ln)
        if m:
            d = m.groupdict()
            label = d["label"]
            # filter out the header "accuracy" line which has a different format
            if label.lower() == "accuracy":
                continue
            rows.append({
                "label": label,
                "precision": float(d["precision"]),
                "recall": float(d["recall"]),
                "f1": float(d["f1"]),
                "support": int(d["support"]),
            })

    if not rows:
        raise ValueError("Could not parse classification_report. Make sure it's the standard sklearn text output.")
    df = pd.DataFrame(rows).set_index("label")
    return df

def load_overall_metrics(metrics_path: str) -> dict:
    with open(metrics_path, "r") as f:
        m = json.load(f)
    # normalize keys we care about
    out = {
        "best_val_loss": float(m.get("best_val_loss", float("nan"))),
        "test_loss": float(m.get("test_loss", float("nan"))),
        "test_acc": float(m.get("test_acc", float("nan"))),
        "test_f1": float(m.get("test_f1", float("nan"))),
    }
    return out

def ensure_out(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

def plot_per_class_f1(df: pd.DataFrame, out_path: str):
    df_sorted = df.sort_values("f1", ascending=True)
    plt.figure(figsize=(10, max(4, 0.25*len(df_sorted))))
    plt.barh(df_sorted.index, df_sorted["f1"])
    plt.xlabel("F1-score")
    plt.title("Per-class F1 (sorted)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_per_class_grouped(df: pd.DataFrame, out_path: str):
    """Grouped bars: precision / recall / f1 per class (top N by support to keep readable)."""
    # if many classes (A–Z + 0–9 = 36), it still fits, but we can optionally restrict
    idx = df.index
    x = range(len(idx))
    w = 0.28
    plt.figure(figsize=(12, max(4, 0.35*len(idx))))
    plt.barh([i - w for i in x], df.loc[idx,"precision"], height=w)
    plt.barh([i for i in x], df.loc[idx,"recall"], height=w)
    plt.barh([i + w for i in x], df.loc[idx,"f1"], height=w)
    plt.yticks(x, idx)
    plt.xlabel("Score")
    plt.legend(["Precision","Recall","F1"], loc="lower right")
    plt.title("Per-class Precision/Recall/F1")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_overall_metrics(metrics: dict, out_path: str):
    names = ["test_acc", "test_f1", "test_loss", "best_val_loss"]
    vals = [metrics.get(k, float("nan")) for k in names]
    plt.figure(figsize=(7,4))
    plt.bar(names, vals)
    plt.title("Overall Metrics")
    for i, v in enumerate(vals):
        try:
            plt.text(i, v, f"{v:.3f}", ha="center", va="bottom")
        except Exception:
            pass
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    ap = argparse.ArgumentParser("Make results table + graphs from runs_simple/")
    ap.add_argument("--run_dir", required=True, help="Path to run dir (e.g., runs_simple)")
    ap.add_argument("--out_dir", default=None, help="Output folder (default: <run_dir>/results)")
    args = ap.parse_args()

    run_dir = args.run_dir
    out_dir = args.out_dir or os.path.join(run_dir, "results")
    ensure_out(out_dir)

    # read files
    report_path = os.path.join(run_dir, "test_report.txt")
    metrics_path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(report_path):
        raise FileNotFoundError(f"Missing: {report_path}")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Missing: {metrics_path}")

    with open(report_path, "r") as f:
        report_txt = f.read()
    df = parse_classification_report_text(report_txt)

    metrics = load_overall_metrics(metrics_path)

    # save tidy table
    csv_path = os.path.join(out_dir, "per_class_metrics.csv")
    df.to_csv(csv_path, float_format="%.4f")

    # also write a compact overall.json for convenience
    with open(os.path.join(out_dir, "overall_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # plots
    plot_per_class_f1(df, os.path.join(out_dir, "per_class_f1.png"))
    plot_per_class_grouped(df, os.path.join(out_dir, "per_class_prf.png"))
    plot_overall_metrics(metrics, os.path.join(out_dir, "overall_metrics.png"))

    # print a short summary
    print("\nSaved:")
    print(f"  - {csv_path}")
    print(f"  - {os.path.join(out_dir, 'per_class_f1.png')}")
    print(f"  - {os.path.join(out_dir, 'per_class_prf.png')}")
    print(f"  - {os.path.join(out_dir, 'overall_metrics.png')}")
    print("\nOverall:")
    for k,v in metrics.items():
        print(f"  {k}: {v:.4f}" if isinstance(v,(int,float)) else f"  {k}: {v}")

if __name__ == "__main__":
    main()
