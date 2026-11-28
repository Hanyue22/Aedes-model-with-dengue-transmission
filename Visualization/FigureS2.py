import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 图片格式配置 (集中调整，无需搜索全文)
# ============================================================
CONFIG = {
    # --- 输出格式 ---
    "format": "png",
    "dpi": 300,
    "save": True,
    "show": True,

    # --- 画布尺寸 ---
    "figsize": (14, 18),

    # --- 字体 ---
    "title_size": 22,
    "axis_label_size": 18,
    "tick_label_size": 16,
    "ts_label_size": 14,

    # --- 颜色 ---
    "color_line": "darkblue",
    "color_errorbar": "red",
    "color_marker_face": "blue",
    "color_grid": "gray",
    "color_ts": "#2166ac",

    # --- 线宽与透明度 ---
    "line_width": 2,
    "marker_size": 8,
    "grid_alpha": 0.5,
    "errorbar_alpha": 0.7,
    "ts_line_width": 1.2,
    "ts_alpha": 0.8,

    # --- 列索引 (0-based) ---
    "col_new_infection": 6,     # G列: New Infection (Pop-infection用)
    "col_introduced": 12,       # M列: Introduced Cases (Pop-infection用)
    "col_native": 13,           # N列: Native Cases (Baseline用)

    # --- 文件匹配 ---
    "pop_file_pattern": r"^pop_infection_(\d+)_.*\.xlsx$",
    "baseline_file_pattern": r"^base_.*\.xlsx$",
    "baseline_param_value": 4000,

    # --- 5 fixed baseline files for time-series ---
    "baseline_ts_files": [
        "base_29876879_rep0_20260422_144433.xlsx",
        "base_29712533_rep0_20260407_130950.xlsx",
        "base_29876880_rep0_20260422_144433.xlsx",
        "base_29876881_rep0_20260422_144433.xlsx",
        "base_29876882_rep0_20260422_144433.xlsx",
    ],

    # --- 图形标签 ---
    "xlabel": "Off-season Aedes Females",
    "ylabel": "New Infections (20 Years)",
    "title": " ",
    "ts_xlabel": "Week",
    "ts_ylabel": "Weekly New Infections",

    # --- Error bar ---
    "capsize": 5,
    "elinewidth": 1,
}

C = CONFIG  # 快捷别名

# 确保在脚本所在目录搜索文件（避免运行目录不一致的问题）
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASELINE_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "Baseline")

# ============================================================
# 1. 读取 Pop-infection 文件
# ============================================================
results = {}  # {参数值: [各replicate的total_native_case]}
pop_pattern = re.compile(C["pop_file_pattern"])

pop_files = [f for f in os.listdir(SCRIPT_DIR)
             if os.path.isfile(os.path.join(SCRIPT_DIR, f))]

for file in pop_files:
    match = pop_pattern.match(file)
    if match:
        param_value = int(match.group(1))

        try:
            filepath = os.path.join(SCRIPT_DIR, file)
            df = pd.read_excel(filepath, usecols=[C["col_new_infection"], C["col_introduced"]])
            # Native = New Infection (G列) - Introduced Cases (M列)
            native_cases_sum = (df.iloc[15:, 0] - df.iloc[15:, 1]).sum()

            if param_value not in results:
                results[param_value] = []
            results[param_value].append(native_cases_sum)

        except Exception as e:
            print(f"处理文件 {file} 时出错: {e}")

# ============================================================
# 2. 读取 Baseline 文件（参数 = 4000）
# ============================================================
baseline_pattern = re.compile(C["baseline_file_pattern"])
param_value = C["baseline_param_value"]

if os.path.isdir(BASELINE_DIR):
    baseline_files = [f for f in os.listdir(BASELINE_DIR)
                      if os.path.isfile(os.path.join(BASELINE_DIR, f))]

    for file in baseline_files:
        if baseline_pattern.match(file):
            try:
                filepath = os.path.join(BASELINE_DIR, file)
                df = pd.read_excel(filepath, usecols=[C["col_native"]])
                native_cases_sum = df.iloc[15:, 0].sum()

                if param_value not in results:
                    results[param_value] = []
                results[param_value].append(native_cases_sum)

            except Exception as e:
                print(f"处理 Baseline 文件 {file} 时出错: {e}")

if not results:
    raise FileNotFoundError("未找到任何匹配的 xlsx 文件。")

# ============================================================
# 3. 计算均值和 SEM (Error Bar)
# ============================================================
sorted_params = sorted(results.keys())
means = [np.mean(results[p]) for p in sorted_params]
errors = [np.std(results[p], ddof=1) / np.sqrt(len(results[p])) if len(results[p]) > 1 else 0 for p in sorted_params]

# ============================================================
# 4. 绘图 — 合并：上方 5 行 baseline time-series，下方 infection analysis
# ============================================================
n_ts = len(C["baseline_ts_files"])
fig = plt.figure(figsize=C["figsize"])

# Two separate grids: top (tight-spaced time-series) + gap + bottom (scatter)
gs_top = fig.add_gridspec(
    n_ts, 1,
    hspace=0.25,
    left=0.12, right=0.97, top=0.97, bottom=0.44,
)
gs_bot = fig.add_gridspec(
    1, 1,
    left=0.12, right=0.97, top=0.35, bottom=0.06,
)

# ── 4a. Baseline time-series (5 rows) ──────────────────────────────────
y_max = 0
all_axes = []
for i, fname in enumerate(C["baseline_ts_files"]):
    ax = fig.add_subplot(gs_top[i, 0])
    all_axes.append(ax)
    fpath = os.path.join(BASELINE_DIR, fname)
    if not os.path.isfile(fpath):
        print(f"  ⚠ skipped: {fpath}")
        continue

    df = pd.read_excel(fpath)
    x = df["Generation"].iloc[15:].values  # week 16+
    y = df["Native New Infections"].iloc[15:].values
    x = np.arange(1, len(x) + 1)  # renumber: week 16 → 1
    y_max = max(y_max, y.max())

    ax.plot(x, y, color=C["color_ts"], linewidth=C["ts_line_width"],
            alpha=C["ts_alpha"])
    ax.set_xlim(1, 1040)
    ax.margins(x=0)
    ax.tick_params(labelsize=C["tick_label_size"])
    ax.grid(True, linestyle="--", alpha=C["grid_alpha"])
    if i < n_ts - 1:
        ax.set_xticklabels([])
        ax.set_xlabel("")
    else:
        ax.set_xlabel(C["ts_xlabel"], fontsize=C["axis_label_size"],
                      fontweight="bold")

# Unified Y limit
for ax in all_axes:
    ax.set_ylim(0, 200)

# ── 4b. Infection analysis (scatter + errorbar, original) ──────────────
ax_scatter = fig.add_subplot(gs_bot[0, 0])

ax_scatter.errorbar(
    sorted_params, means, yerr=errors,
    fmt="-o", capsize=C["capsize"],
    ecolor=C["color_errorbar"],
    markerfacecolor=C["color_marker_face"],
    color=C["color_line"],
    linewidth=C["line_width"],
    markersize=C["marker_size"],
    alpha=C["errorbar_alpha"],
)

ax_scatter.set_xticks(sorted_params)
ax_scatter.set_xticklabels([str(v * 2) for v in sorted_params])

ax_scatter.set_xlabel(C["xlabel"], fontsize=C["axis_label_size"],
                      fontweight="bold", labelpad=12)
ax_scatter.set_ylabel(C["ylabel"], fontsize=C["axis_label_size"],
                      fontweight="bold", labelpad=12)
ax_scatter.tick_params(axis="both", labelsize=C["tick_label_size"])
ax_scatter.grid(True, linestyle="--", alpha=C["grid_alpha"])

# Shared Y label for time-series rows —— 与下方 ylabel 用同一套对齐逻辑，
# 使其像普通 y 轴标题一样紧贴 Y 轴（标签右缘与下方 ylabel 右缘对齐）
fig.canvas.draw()
_inv = fig.transFigure.inverted()
_scatter_bb = ax_scatter.yaxis.label.get_window_extent(
    fig.canvas.get_renderer()).transformed(_inv)
_ts_axes = [ax for ax in all_axes if ax.get_visible()]
_ts_top = max(ax.get_position().y1 for ax in _ts_axes)
_ts_bottom = min(ax.get_position().y0 for ax in _ts_axes)
_ts_label = fig.text(_scatter_bb.x1, (_ts_top + _ts_bottom) / 2, C["ts_ylabel"],
                     fontsize=C["axis_label_size"], fontweight="bold",
                     rotation=90, va="center", ha="right")

# ============================================================
# 5. 保存与显示
# ============================================================
output_filename = os.path.join(SCRIPT_DIR, "infection_analysis_plot." + C["format"])
if C["save"]:
    plt.savefig(output_filename, dpi=C["dpi"])
    print(f"已保存: {output_filename}")
if C["show"]:
    plt.show()
