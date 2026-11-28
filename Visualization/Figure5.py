import os
import re
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
# 🚀 导入 FixedLocator 处理不规则刻度，MultipleLocator 处理子刻度
from matplotlib.ticker import FuncFormatter, FixedLocator, MultipleLocator
from collections import defaultdict

# ==================== 0. 全局自定义配置 ====================
# ---- 数据参数 ----
PLOT_START_WEEK = 16  # 起始周数 (对应 Excel 第 16 行，坐标轴将显示为 1)
PLOT_END_WEEK = 171   # 结束周数
WEEKS_PER_YEAR = 52
BASELINE_PATH = "/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline"
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))  # 输出到脚本所在目录

COLUMN_FERTILE_FEMALE = 3
COLUMN_DR = 15
COLUMN_R1 = 16

# ---- 图片样式参数 (所有图片) ----
PLOT_STYLE = {
    "dpi": 300,
    "figsize": (20, 18),

    # 图1 字号
    "fig1_title_fontsize": 20,
    "fig1_label_fontsize": 20,
    "fig1_baseline_color": 'black',
    "fig1_linewidth": 1.5,
    "fig1_marker_size": 5,

    # 图2 & 图3 共用字号
    "fig23_title_fontsize": 20,
    "fig23_label_fontsize": 20,
    "fig23_linewidth": 2,
    "fig23_ylim": (-0.05, 1.05),
    "fig23_grid_alpha": 0.6,
    "tick_label_fontsize": 18,
    "legend_fontsize": 18,
    "legend_title_fontsize": 19,
    "legend_frame_alpha": 0.95,

    # 图2 颜色 (青色系 + 绿色系)
    "fig2_group1_color": "#00BCD4",       # 28_0.001: 青色 cyan
    "fig2_group2_color": "#D01E21",       # 40_0.001: 绿色 green
    "fig2_ff_group1_color": "#00BCD4",    # 28_0.001 FF: 浅青色 (副轴)
    "fig2_ff_group2_color": "#D01E21",    # 40_0.001 FF: 浅绿色 (副轴)

    # 图3 颜色 (红色系 + 粉色系)
    "fig3_group1_color": "#8533F7",       # 34_0.01: 红色 red
    "fig3_group2_color": "#D8CB1F",       # 40_0.01: 粉色 pink
    "fig3_ff_group1_color": "#8533F7",    # 34_0.01 FF: 浅红色 (副轴)
    "fig3_ff_group2_color": "#D8CB1F",    # 40_0.01 FF: 浅粉色 (副轴)

    # 副轴 Baseline FF 共用
    "baseline_ff_color": "#000000",
    "baseline_ff_linewidth": 1.8,
    "baseline_ff_alpha": 1.0,
    "twin_ylabel_color": "#000000",
    # 图2/图3 副 y 轴标题和副轴 tick label 之间的距离；调大 = 标题更靠右
    "fig23_twin_ylabel_pad": 18,

    # 布局
    # left 调大 = 左侧留更多空间，避免统一 ylabel 后被裁掉
    "subplots_adjust_left": 0.12,
    # right 调小 = 主图区域变窄，右侧给副轴和 legend 留更多空间
    "subplots_adjust_right": 0.62,
    # 三张图左侧 ylabel 的统一位置；x 越小越靠左，y=0.5 表示垂直居中
    "left_ylabel_coords": (-0.12, 0.5),
    # 图1 legend 位置；第一个数越大越靠右，第二个数越大越靠上
    "fig1_legend_anchor": (1.2, 1.0),
    # 图2/图3 legend 位置；x 越大越靠右，可避开副轴 tick label/ylabel
    "dynamics_legend_x": 1.20,
    "dynamics_color_legend_y": 1.0,
    "dynamics_line_legend_y": 0.60,

    # X 轴刻度间隔 (换算后的周数)
    "fig1_tick_interval": 5,
    "fig23_tick_interval": 10,
}

# ---- 自动计算派生变量 ----
WINDOW_START_IDX = PLOT_START_WEEK - 1
WINDOW_END_IDX = PLOT_END_WEEK
EXPECTED_LEN = PLOT_END_WEEK - PLOT_START_WEEK + 1
x_dyn = np.arange(PLOT_START_WEEK, PLOT_END_WEEK + 1)


# 定义 X 轴标签转换函数：显示值 = 实际周数 - 15
def week_formatter(x, pos):
    return f"{int(x - 15)}"


# =========================================================

# --- 1. 数据收集与预处理 ---

# A. 计算 Baseline 基线数据
baseline_files = glob.glob(os.path.join(BASELINE_PATH, "*.xlsx"))
if not baseline_files:
    print("Warning: 未找到 Baseline 文件")
    base_vmac = 0
    baseline_ts_avg = np.zeros(EXPECTED_LEN)
else:
    all_vals_scalar = []
    baseline_series_list = []
    for f in baseline_files:
        df = pd.read_excel(f, header=0)
        all_vals_scalar.append(df.iloc[15:, COLUMN_FERTILE_FEMALE].mean())
        slice_data = df.iloc[WINDOW_START_IDX:WINDOW_END_IDX, COLUMN_FERTILE_FEMALE].values
        if len(slice_data) == EXPECTED_LEN:
            baseline_series_list.append(slice_data)

    base_vmac = np.mean(all_vals_scalar)
    baseline_ts_avg = np.mean(baseline_series_list, axis=0) if baseline_series_list else np.zeros(EXPECTED_LEN)

print(f"Baseline: {base_vmac:.2f}")

# B. 解析实验组文件
file_list = glob.glob(os.path.join(OUTPUT_DIR, "sup_drop_*.xlsx"))

data_tree = defaultdict(lambda: defaultdict(list))
fig2_raw = {'28_0.001': {'DR': [], 'R1': [], 'FF': []}, '40_0.001': {'DR': [], 'R1': [], 'FF': []}}
fig3_raw = {'34_0.01': {'DR': [], 'R1': [], 'FF': []}, '40_0.01': {'DR': [], 'R1': [], 'FF': []}}

pattern = re.compile(r'sup_drop_(\d+)_([\d\.]+)_.*_rep\d+')

for f in file_list:
    bname = os.path.basename(f)
    match = pattern.search(bname)

    if match:
        dt = int(match.group(1))
        group_id = match.group(2)

        xlsx = pd.ExcelFile(f, engine='openpyxl')
        for sheet in xlsx.sheet_names:
            df = pd.read_excel(xlsx, sheet_name=sheet)
            series_ff = df.iloc[:, COLUMN_FERTILE_FEMALE].values
            start_idx = dt + 51
            end_idx = start_idx + 52
            if end_idx <= len(series_ff):
                avg = np.mean(series_ff[start_idx:end_idx])
                data_tree[group_id][dt].append(avg)

            df_slice = df.iloc[WINDOW_START_IDX:WINDOW_END_IDX]
            if len(df_slice) == EXPECTED_LEN:
                dr_curve = df_slice.iloc[:, COLUMN_DR].values
                r1_curve = df_slice.iloc[:, COLUMN_R1].values
                ff_curve = df_slice.iloc[:, COLUMN_FERTILE_FEMALE].values

                if bname.startswith("sup_drop_28_0.001"):
                    fig2_raw['28_0.001']['DR'].append(dr_curve)
                    fig2_raw['28_0.001']['R1'].append(r1_curve)
                    fig2_raw['28_0.001']['FF'].append(ff_curve)
                elif bname.startswith("sup_drop_40_0.001"):
                    fig2_raw['40_0.001']['DR'].append(dr_curve)
                    fig2_raw['40_0.001']['R1'].append(r1_curve)
                    fig2_raw['40_0.001']['FF'].append(ff_curve)
                elif bname.startswith("sup_drop_34_0.01"):
                    fig3_raw['34_0.01']['DR'].append(dr_curve)
                    fig3_raw['34_0.01']['R1'].append(r1_curve)
                    fig3_raw['34_0.01']['FF'].append(ff_curve)
                elif bname.startswith("sup_drop_40_0.01"):
                    fig3_raw['40_0.01']['DR'].append(dr_curve)
                    fig3_raw['40_0.01']['R1'].append(r1_curve)
                    fig3_raw['40_0.01']['FF'].append(ff_curve)


def average_curves(raw_dict):
    avg_dict = {}
    for key, metrics in raw_dict.items():
        avg_dict[key] = {}
        for m in ['DR', 'R1', 'FF']:
            avg_dict[key][m] = np.mean(metrics[m], axis=0) if metrics[m] else np.array([])
    return avg_dict


def add_dynamics_legends(ax, curves, show_baseline_ff):
    color_handles = [
        Line2D([0], [0], color=curve["color"], linewidth=PLOT_STYLE["fig23_linewidth"],
               label=f'Drop week {curve["week_label"]}')
        for curve in curves
    ]
    if show_baseline_ff:
        color_handles.append(
            Line2D([0], [0], color=PLOT_STYLE["baseline_ff_color"],
                   linewidth=PLOT_STYLE["baseline_ff_linewidth"],
                   label='Baseline')
        )

    color_legend = ax.legend(
        handles=color_handles,
        bbox_to_anchor=(PLOT_STYLE["dynamics_legend_x"], PLOT_STYLE["dynamics_color_legend_y"]),
        loc='upper left',
        fontsize=PLOT_STYLE["legend_fontsize"],
        title_fontsize=PLOT_STYLE["legend_title_fontsize"],
        frameon=True,
        framealpha=PLOT_STYLE["legend_frame_alpha"],
        borderaxespad=0,
    )
    ax.add_artist(color_legend)

    metric_handles = [
        Line2D([0], [0], color='black', linestyle='-', linewidth=PLOT_STYLE["fig23_linewidth"],
               label='Fertile females'),
        Line2D([0], [0], color='black', linestyle='--', linewidth=PLOT_STYLE["fig23_linewidth"],
               label='Drive allele'),
        Line2D([0], [0], color='black', linestyle=':', linewidth=PLOT_STYLE["baseline_ff_linewidth"],
               label='R1 allele'),
    ]

    ax.legend(
        handles=metric_handles,
        bbox_to_anchor=(PLOT_STYLE["dynamics_legend_x"], PLOT_STYLE["dynamics_line_legend_y"]),
        loc='upper left',
        fontsize=PLOT_STYLE["legend_fontsize"],
        title_fontsize=PLOT_STYLE["legend_title_fontsize"],
        frameon=True,
        framealpha=PLOT_STYLE["legend_frame_alpha"],
        borderaxespad=0,
    )


fig2_avg = average_curves(fig2_raw)
fig3_avg = average_curves(fig3_raw)

# --- 2. 画布绘制 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 13), dpi=PLOT_STYLE["dpi"])

X_LIMITS_DYNAMICS = (PLOT_START_WEEK - 0.5, PLOT_END_WEEK + 0.5)

# ==================== FIGURE 1 ====================
sorted_groups = sorted(data_tree.keys(), key=float)
all_dts = set()
for group in sorted_groups:
    dts = sorted(data_tree[group].keys())
    all_dts.update(dts)
    means = [np.mean(data_tree[group][d]) for d in dts]
    sems = [np.std(data_tree[group][d], ddof=1) / np.sqrt(len(data_tree[group][d]))
            if len(data_tree[group][d]) > 1 else 0 for d in dts]
    ax1.errorbar(dts, means, yerr=sems,
                 marker='o', markersize=PLOT_STYLE["fig1_marker_size"],
                 label=f'R1 Rate = {group}', linewidth=PLOT_STYLE["fig1_linewidth"],
                 capsize=4, elinewidth=1.2)

ax1.axhline(y=base_vmac, color=PLOT_STYLE["fig1_baseline_color"], linestyle='--',
            linewidth=PLOT_STYLE["fig1_linewidth"], label='Baseline', zorder=2)
ax1.set_title('Average Fertile Female',
              fontsize=PLOT_STYLE["fig1_title_fontsize"], weight='bold')
ax1.set_ylabel('Average Fertile Female Population', fontsize=PLOT_STYLE["fig1_label_fontsize"])
ax1.set_xlabel('Drop Week', fontsize=PLOT_STYLE["fig1_label_fontsize"])
ax1.legend(bbox_to_anchor=PLOT_STYLE["fig1_legend_anchor"], loc='upper left',
           fontsize=PLOT_STYLE["legend_fontsize"],
           title_fontsize=PLOT_STYLE["legend_title_fontsize"],
           frameon=True,
           framealpha=PLOT_STYLE["legend_frame_alpha"],
           borderaxespad=0)
ax1.tick_params(axis='both', which='major', labelsize=PLOT_STYLE["tick_label_fontsize"])

if all_dts:
    max_dt = max(all_dts)
    ax1.set_xlim(PLOT_START_WEEK - 0.5, max_dt + 2)

    tick_int = PLOT_STYLE["fig1_tick_interval"]
    fig1_converted_ticks = [1] + list(range(tick_int, max_dt - 15 + tick_int, tick_int))
    fig1_physical_ticks = [c + 15 for c in fig1_converted_ticks]

    ax1.xaxis.set_major_locator(FixedLocator(fig1_physical_ticks))
    ax1.xaxis.set_major_formatter(FuncFormatter(week_formatter))
    ax1.xaxis.set_minor_locator(MultipleLocator(1))
    ax1.tick_params(which='minor', length=0)
    ax1.grid(True, which='both', linestyle=':', alpha=0.6)

# ==================== FIGURES 2 & 3: 动力学 (新颜色 + 实验组 FF 副轴) ====================

# 公共 X 轴刻度
tick_int23 = PLOT_STYLE["fig23_tick_interval"]
fig23_converted_ticks = [1] + list(range(tick_int23, PLOT_END_WEEK - 15 + tick_int23, tick_int23))
fig23_physical_ticks = [c + 15 for c in fig23_converted_ticks]

# 差异化配置 (颜色从 PLOT_STYLE 读取)
dynamics_config = [
    {
        "ax": ax2,
        "title": "R1 rate = 0.001",
        "data_source": fig2_avg,
        "curves": [
            {"key": "28_0.001", "color": PLOT_STYLE["fig2_group1_color"],
             "ff_color": PLOT_STYLE["fig2_ff_group1_color"], "week_label": 13},
            {"key": "40_0.001", "color": PLOT_STYLE["fig2_group2_color"],
             "ff_color": PLOT_STYLE["fig2_ff_group2_color"], "week_label": 25},
        ],
    },
]

for cfg in dynamics_config:
    ax = cfg["ax"]
    data = cfg["data_source"]

    # A. 主坐标轴：DR (实线) + R1 (虚线)
    for curve in cfg["curves"]:
        k = curve["key"]
        if data[k]['DR'].size > 0:
            ax.plot(x_dyn, data[k]['DR'], color=curve["color"], linestyle='--',
                    linewidth=PLOT_STYLE["fig23_linewidth"],
                    label=f'Drop at week {curve["week_label"]} - DR')
            ax.plot(x_dyn, data[k]['R1'], color=curve["color"], linestyle=':',
                    linewidth=PLOT_STYLE["fig23_linewidth"],
                    label=f'Drop at week {curve["week_label"]} - R1')

    # B. 公共样式
    ax.set_title(cfg["title"], fontsize=PLOT_STYLE["fig23_title_fontsize"], weight='bold')
    ax.set_xlabel('Week', fontsize=PLOT_STYLE["fig23_label_fontsize"])
    ax.set_ylabel('Allele Frequency', fontsize=PLOT_STYLE["fig23_label_fontsize"])
    ax.set_ylim(PLOT_STYLE["fig23_ylim"])
    ax.set_xlim(X_LIMITS_DYNAMICS)
    ax.grid(True, linestyle=':', alpha=PLOT_STYLE["fig23_grid_alpha"])
    ax.tick_params(axis='both', which='major', labelsize=PLOT_STYLE["tick_label_fontsize"])

    # C. X 轴刻度
    ax.xaxis.set_major_locator(FixedLocator(fig23_physical_ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(week_formatter))

    # D. 副轴：Baseline FF + 实验组 FF
    if baseline_ts_avg.any():
        ax_twin = ax.twinx()

        # Baseline fertile female (灰色虚线)
        ax_twin.plot(x_dyn, baseline_ts_avg,
                     color=PLOT_STYLE["baseline_ff_color"], linestyle='-',
                     linewidth=PLOT_STYLE["baseline_ff_linewidth"],
                     alpha=PLOT_STYLE["baseline_ff_alpha"],
                     label='Baseline Fertile Female')

        # 实验组 fertile female (对应颜色虚线)
        for curve in cfg["curves"]:
            k = curve["key"]
            if data[k]['FF'].size > 0:
                ax_twin.plot(x_dyn, data[k]['FF'],
                             color=curve["ff_color"], linestyle='-',
                             linewidth=PLOT_STYLE["baseline_ff_linewidth"],
                             alpha=PLOT_STYLE["baseline_ff_alpha"],
                             label=f'Drop at week {curve["week_label"]} - FF')

        ax_twin.set_ylabel('Fertile Female Population',
                           color=PLOT_STYLE["twin_ylabel_color"],
                           fontsize=PLOT_STYLE["fig23_label_fontsize"],
                           labelpad=PLOT_STYLE["fig23_twin_ylabel_pad"])
        ax_twin.tick_params(axis='y', which='major',
                            labelsize=PLOT_STYLE["tick_label_fontsize"],
                            colors=PLOT_STYLE["twin_ylabel_color"])

    add_dynamics_legends(ax, cfg["curves"], baseline_ts_avg.any())

# ==================== 布局与输出 ====================
plt.tight_layout()
for ax in (ax1, ax2):
    ax.yaxis.set_label_coords(*PLOT_STYLE["left_ylabel_coords"])
fig.subplots_adjust(left=PLOT_STYLE["subplots_adjust_left"],
                    right=PLOT_STYLE["subplots_adjust_right"],
                    hspace=0.4)

plt.savefig(os.path.join(OUTPUT_DIR, 'Integrated_Group_Dynamics_Report.png'), dpi=PLOT_STYLE["dpi"])
