#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot mean DR_1 and R1_1 across all replicates for the
`mod_hs_0.75_0.001*` xlsx files in this folder.

x axis: generation - 15  (generation 16 -> 1)

Outputs (written next to this script):
    dr_r1_mean.png
    dr_r1_mean.csv
"""

import os
import re
import glob

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================= 配置 =================
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATTERN = "mod_hs_0.75_0.001*.xlsx"
GEN_START = 16          # 第一代画在 x = 1
GEN_OFFSET = GEN_START - 1   # x = generation - 15
COLS = ["Generation", "DR_1", "R1_1"]
OUT_PNG = os.path.join(DATA_DIR, "dr_r1_mean.png")
OUT_CSV = os.path.join(DATA_DIR, "dr_r1_mean.csv")

FIG_SIZE = (14, 10.5)     # 高度比原来 (14, 7) 加高 50%
LABEL_FONTSIZE = 34
TICK_FONTSIZE = 26
TITLE_FONTSIZE = 36
LEGEND_FONTSIZE = 30
LINEWIDTH = 3.0
LABELPAD = 24             # 轴 label 与坐标轴的距离
TITLEPAD = 40             # 标题与坐标区的距离

# ---- 坐标轴 / 文字 ----
X_MIN, X_MAX = 1, 400     # x 轴从 week 1（= gen 16）开始
Y_MIN, Y_MAX = 0.0, 1.0   # y 轴范围
XLABEL = "Week"
YLABEL = "Allele Frequency"
TITLE = "Allele Frequency"

COLORS = {"DR": "#d62728", "R1": "#1f77b4"}
LABELS = {"DR": "Drive Allele", "R1": "Functional Resistance Allele"}


def rep_id(path):
    """提取 rep 编号用于排序/汇报"""
    m = re.search(r"_rep(\d+)_", os.path.basename(path))
    return int(m.group(1)) if m else -1


def load_one(path):
    df = pd.read_excel(path, sheet_name=0, usecols=COLS)
    df = df.dropna(subset=["Generation"])
    df["Generation"] = df["Generation"].astype(int)
    df = df[df["Generation"] >= GEN_START].copy()
    return df.set_index("Generation").sort_index()


def main():
    files = sorted(glob.glob(os.path.join(DATA_DIR, FILE_PATTERN)), key=rep_id)
    if not files:
        raise SystemExit(f"No files matched {FILE_PATTERN} in {DATA_DIR}")

    print(f"Found {len(files)} replicate files:")
    for f in files:
        print("   ", os.path.basename(f))

    dr_series, r1_series = [], []
    for f in files:
        df = load_one(f)
        dr_series.append(df["DR_1"].astype(float).rename(rep_id(f)))
        r1_series.append(df["R1_1"].astype(float).rename(rep_id(f)))

    dr_all = pd.concat(dr_series, axis=1).sort_index()
    r1_all = pd.concat(r1_series, axis=1).sort_index()

    common = dr_all.index.intersection(r1_all.index)
    dr_all, r1_all = dr_all.loc[common], r1_all.loc[common]

    summary = pd.DataFrame({
        "time": common - GEN_OFFSET,
        "DR_mean": dr_all.mean(axis=1).values,
        "DR_sd": dr_all.std(axis=1, ddof=1).values,
        "R1_mean": r1_all.mean(axis=1).values,
        "R1_sd": r1_all.std(axis=1, ddof=1).values,
        "n_rep": dr_all.notna().sum(axis=1).values,
    })
    summary.to_csv(OUT_CSV, index=False)
    print(f"Saved table -> {OUT_CSV}")

    # ---------- plot ----------
    fig, ax = plt.subplots(figsize=FIG_SIZE)

    ax.plot(summary["time"], summary["DR_mean"], color=COLORS["DR"],
            lw=LINEWIDTH, label=LABELS["DR"])
    ax.plot(summary["time"], summary["R1_mean"], color=COLORS["R1"],
            lw=LINEWIDTH, label=LABELS["R1"])

    ax.set_xlabel(XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
    ax.set_ylabel(YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
    ax.set_title(TITLE, fontsize=TITLE_FONTSIZE, pad=TITLEPAD)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.grid(alpha=0.3, linestyle="--", linewidth=0.6)
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)
    ax.legend(fontsize=LEGEND_FONTSIZE, frameon=False,
              loc="upper center", bbox_to_anchor=(0.5, -0.20),
              ncol=2, handlelength=1.6, columnspacing=1.2)

    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    print(f"Saved figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
