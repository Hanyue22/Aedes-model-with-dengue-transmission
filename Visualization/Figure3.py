#!/usr/bin/env python3
"""
合并 F1CD.py 与 F1EF.py，生成全部 7 张图。
修改点：infections_threshold_heatmap.png 中，success rate >= 0.9 的格子留白不展示。
"""

import os
import glob
import re
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import seaborn as sns

# ======================== 配置区域 ========================

BASE_DATA_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

TITLE_FONTSIZE = 25
LABEL_FONTSIZE = 25
TICK_FONTSIZE = 18
TEXT_FONTSIZE = 12
CBAR_FONTSIZE = 20
LABEL_PAD = 10
TITLE_PAD = 30
    
# ---- F1CD 图表标题 ----
FIG1_TITLE = "Population Outcomes"
FIG1_XLABEL = "Drive Conversion Rate"
FIG1_YLABEL = "Fraction Functional Resistance"

FIG2_TITLE = "New Infections (20 Years)"
FIG2_XLABEL = "Drive Conversion Rate"
FIG2_YLABEL = "Fraction Functional Resistance"

FIG3_TITLE = "Annual New Infections (Last 10 Years)"
FIG3_XLABEL = "Drive Conversion Rate"
FIG3_YLABEL = "Fraction Functional Resistance"

FIG_SIZE = (12, 8)
HEATMAP_RECT = [0.10, 0.14, 0.72, 0.76]
CBAR_RECT = [0.75, 0.08, 0.03, 0.84]
LINE_PLOT_RECT = [0.10, 0.12, 0.76, 0.78]

SUPPRESSION_THRESHOLD = 1055
LAST_10_YEARS_WEEKS = 520
WEEKS_MAX = 1040
RED_FOCUS_MAX = 200
RED_FOCUS_FRACTION = 0.85
MAX_GEN = 1055
# 图 "Avg Years with Infections < 10% of Baseline" 的 colorbar 刻度（整数，单位：年）
YEARS_CBAR_TICKS = [0, 4, 8, 12, 16, 20]

# ---- F1EF 常量 ----
YEAR_START = 16
WEEKS_PER_YEAR = 52
TOTAL_YEARS = 20

LINE_PLOT_PARAMS = [
    (0.75, 5e-05, {'DR': '#1f77b4', 'R1': '#aec7e8', 'Fertile Female Number': '#1f77b4'}),
    (0.90, 5e-05, {'DR': '#d62728', 'R1': '#ff9896', 'Fertile Female Number': '#d62728'}),
]

# ======================== 工具函数 ========================

def get_text_color(bg_color):
    """根据背景色亮度返回 'white' 或 'black'"""
    r, g, b = bg_color[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return 'white' if luminance < 0.5 else 'black'


def format_scientific_label(value):
    """将刻度/图例标签格式化为 a×10^b 形式（mathtext，不使用 e 记法）"""
    v = float(value)
    if not np.isfinite(v) or v == 0:
        return np.format_float_positional(v, trim='-')

    # 绝对值 >= 0.1 时保持普通小数写法，避免把 0.5 写成 5×10^-1
    if abs(v) >= 0.1:
        return np.format_float_positional(v, trim='-')

    exp = int(np.floor(np.log10(abs(v))))
    mant = float(f'{v / (10 ** exp):.10g}')
    if abs(mant) >= 10:
        mant /= 10
        exp += 1
    elif abs(mant) < 1:
        mant *= 10
        exp -= 1

    mant_str = f'{mant:g}'
    return rf"${mant_str} \times 10^{{{exp}}}$"


def parse_experiment_params(file_path):
    """从文件名解析 Drive Conversion Rate 和 R1 Rate"""
    parts = os.path.basename(file_path).split('_')
    try:
        return float(parts[3]), float(parts[4])
    except (IndexError, ValueError):
        return None, None


def weeks_to_rdbu_position(weeks):
    """将消除周数映射到 RdBu 色条位置"""
    weeks = np.clip(weeks, 1, WEEKS_MAX)
    if weeks <= RED_FOCUS_MAX:
        pct = (weeks - 1) / (RED_FOCUS_MAX - 1) * RED_FOCUS_FRACTION
    else:
        pct = RED_FOCUS_FRACTION + (weeks - RED_FOCUS_MAX) / (WEEKS_MAX - RED_FOCUS_MAX) * (1 - RED_FOCUS_FRACTION)
    return 1.0 - 0.5 * pct


def weeks_to_cbar_value(weeks):
    return 2 * weeks_to_rdbu_position(weeks) - 1


# ======================== Baseline 计算 ========================

def calculate_baseline_means():
    """F1CD 方式：计算 Fertile Female 均值和 Native Infections 总和均值"""
    base_files = glob.glob(os.path.join(BASE_DATA_DIR, '*.xlsx'))
    if not base_files:
        print(f"⚠️ 警告：在 {BASE_DATA_DIR} 中未找到 Baseline 文件！")
        return 20267, 8000

    female_means = []
    infection_sums = []

    for f in base_files:
        try:
            df = pd.read_excel(f, header=0)
            female_means.append(df.iloc[15:, 3].mean())
            infection_sums.append(df.iloc[15:, 13].sum())
        except Exception as e:
            print(f"读取文件 {f} 失败: {e}")
            continue

    return np.mean(female_means), np.mean(infection_sums)


def calculate_baseline_annual_avg():
    """F1EF 方式：计算 Baseline 年均感染数（native = col6 - col12）及 10% 阈值"""
    base_files = [f for f in os.listdir(BASE_DATA_DIR) if f.startswith('base') and f.endswith('.xlsx')]
    all_baseline_annual_sums = []

    print(f"正在处理 {len(base_files)} 个 Baseline 文件...")
    for f in base_files:
        df = pd.read_excel(os.path.join(BASE_DATA_DIR, f), header=0)
        native_infections = df.iloc[:, 6] - df.iloc[:, 12]

        for year in range(TOTAL_YEARS):
            start_idx = YEAR_START + year * WEEKS_PER_YEAR - 1
            end_idx = start_idx + WEEKS_PER_YEAR
            year_data = native_infections.iloc[start_idx:end_idx]
            if not year_data.empty:
                all_baseline_annual_sums.append(year_data.sum())

    global_base_annual_sum_avg = np.mean(all_baseline_annual_sums)
    threshold = global_base_annual_sum_avg * 0.1

    print(f"\n[基准确认]")
    print(f"Baseline 平均每年总感染数: {global_base_annual_sum_avg:.2f}")
    print(f"对比阈值 (10%): {threshold:.2f}")

    return global_base_annual_sum_avg, threshold


# ======================== 统一数据处理 ========================

def process_all_data(threshold):
    """
    一次遍历所有实验文件，同时计算 F1CD 和 F1EF 所需指标。
    返回:
        cd_results:       F1CD 图表所需数据
        max_success_found: F1CD 最大成功消除周数
        ef_grouped:       F1EF 图表所需分组数据
    """
    file_list = glob.glob(os.path.join(EXP_DATA_DIR, "sup_with_r1_*.xlsx"))

    # --- F1CD 结构 ---
    cd_results = {}
    max_success_found = 0

    # --- F1EF 结构 ---
    ef_grouped = {}

    if not file_list:
        print("⚠️ 未找到实验文件！")
        return None, 0, None

    for file in file_list:
        conv, fit = parse_experiment_params(file)
        if conv is None:
            continue

        param_key = (conv, fit)
        df = pd.read_excel(file, header=0)
        max_gen_val = df.iloc[:, 0].max()

        # ========== F1CD 指标 ==========
        if param_key not in cd_results:
            cd_results[param_key] = {
                'success_gens': [],
                'fail_females': [],
                'infections': [],
                'late_annual_infections': []
            }

        infection_sum = df.iloc[:, 13].sum()
        late_window_start = SUPPRESSION_THRESHOLD - LAST_10_YEARS_WEEKS
        late_window = df[(df.iloc[:, 0] > late_window_start) & (df.iloc[:, 0] <= SUPPRESSION_THRESHOLD)]
        late_annual_infection = late_window.iloc[:, 13].sum() / (LAST_10_YEARS_WEEKS / 52)

        if max_gen_val >= SUPPRESSION_THRESHOLD:
            avg_female = df.iloc[-520:, 3].mean()
            cd_results[param_key]['fail_females'].append(avg_female)
        else:
            suppression_weeks = max_gen_val - 15
            cd_results[param_key]['success_gens'].append(suppression_weeks)
            if suppression_weeks > max_success_found:
                max_success_found = suppression_weeks

        cd_results[param_key]['infections'].append(infection_sum)
        cd_results[param_key]['late_annual_infections'].append(late_annual_infection)

        # ========== F1EF 指标 ==========
        is_success = 1 if max_gen_val < MAX_GEN else 0

        is_drive_loss = False
        if is_success == 0:
            final_gen_row = df[df.iloc[:, 0] == MAX_GEN]
            if not final_gen_row.empty:
                dr_val = final_gen_row.iloc[0, 15]
                r1_val = final_gen_row.iloc[0, 16]
                if dr_val == 0 and r1_val == 0:
                    is_drive_loss = True

        native_infections = df.iloc[:, 13]
        file_annual_sums = []
        for year in range(TOTAL_YEARS):
            start = YEAR_START + year * WEEKS_PER_YEAR - 1
            end = start + WEEKS_PER_YEAR
            year_slice = native_infections.iloc[start:end]
            file_annual_sums.append(year_slice.sum() if not year_slice.empty else 0)

        replicate_years_below = sum(1 for y_sum in file_annual_sums if y_sum < threshold)

        if param_key not in ef_grouped:
            ef_grouped[param_key] = {
                'success_count': 0,
                'total_replicates': 0,
                'annual_sums_accumulator': np.zeros(TOTAL_YEARS),
                'valid_replicates': 0,
                'valid_years_below_threshold': 0
            }

        ef_grouped[param_key]['success_count'] += is_success
        ef_grouped[param_key]['total_replicates'] += 1
        ef_grouped[param_key]['annual_sums_accumulator'] += np.array(file_annual_sums)

        if is_success == 0 and not is_drive_loss:
            ef_grouped[param_key]['valid_replicates'] += 1
            ef_grouped[param_key]['valid_years_below_threshold'] += replicate_years_below

    return cd_results, max_success_found, ef_grouped


# ======================== F1CD 图表 ========================

def draw_cd_plots(results, actual_max_gen, base_female_mean, base_inf_mean):
    """绘制 F1CD 的 3 张热力图"""
    convs = sorted(list(set(k[0] for k in results.keys())))
    fits = sorted(list(set(k[1] for k in results.keys())))

    cmap_rdbu = plt.cm.RdBu_r

    # ---------- 图1：Population ----------
    fig1 = plt.figure(figsize=FIG_SIZE)
    ax1 = fig1.add_axes(HEATMAP_RECT)
    cax1 = fig1.add_axes(CBAR_RECT)

    ax1.set_xlim(0, len(convs))
    ax1.set_ylim(0, len(fits))
    ax1.set_aspect('equal')

    for i, f in enumerate(fits):
        for j, c in enumerate(convs):
            data = results.get((c, f), None)
            if not data:
                continue
            x, y = j, i
            s_list, f_list = data['success_gens'], data['fail_females']

            if f_list and not s_list:
                val = np.mean(f_list)
                pct = np.clip(val / base_female_mean, 0, 1)
                face_color = cmap_rdbu(0.5 - 0.5 * pct)
                ax1.add_patch(mpatches.Rectangle((x, y), 1, 1, facecolor=face_color, edgecolor='white', linewidth=0.5))
                ax1.text(x + 0.5, y + 0.5, f"{val:.0f}", color=get_text_color(face_color), ha='center', va='center',
                         fontsize=TEXT_FONTSIZE)

            elif s_list and not f_list:
                val = np.mean(s_list)
                face_color = cmap_rdbu(weeks_to_rdbu_position(val))
                ax1.add_patch(mpatches.Rectangle((x, y), 1, 1, facecolor=face_color, edgecolor='white', linewidth=0.5))
                ax1.text(x + 0.5, y + 0.5, f"{val:.0f}", color=get_text_color(face_color), ha='center', va='center',
                         fontsize=TEXT_FONTSIZE)

            elif s_list and f_list:
                b_val, r_val = np.mean(f_list), np.mean(s_list)
                b_pct = np.clip(b_val / base_female_mean, 0, 1)
                b_color = cmap_rdbu(0.5 - 0.5 * b_pct)
                r_color = cmap_rdbu(weeks_to_rdbu_position(r_val))

                ax1.add_patch(mpatches.Polygon([(x, y), (x, y + 1), (x + 1, y + 1)], facecolor=b_color, edgecolor='white',
                                               linewidth=0.5))
                ax1.add_patch(
                    mpatches.Polygon([(x, y), (x + 1, y), (x + 1, y + 1)], facecolor=r_color, edgecolor='white',
                                     linewidth=0.5))

                ax1.text(x + 0.25, y + 0.65, f"{b_val:.0f}", ha='center', va='center', fontsize=TEXT_FONTSIZE - 1,
                         color=get_text_color(b_color))
                ax1.text(x + 0.75, y + 0.35, f"{r_val:.0f}", ha='center', va='center', fontsize=TEXT_FONTSIZE - 1,
                         color=get_text_color(r_color))

    ax1.set_xticks(np.arange(len(convs)) + 0.5)
    ax1.set_xticklabels(convs, fontsize=TICK_FONTSIZE)
    ax1.set_yticks(np.arange(len(fits)) + 0.5)
    ax1.set_yticklabels([format_scientific_label(f) for f in fits], fontsize=TICK_FONTSIZE, rotation=0)

    ax1.set_xlabel(FIG1_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_ylabel(FIG1_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_title(FIG1_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)

    ax1.invert_yaxis()
    sm = ScalarMappable(norm=Normalize(vmin=-1, vmax=1), cmap=cmap_rdbu)
    cbar = fig1.colorbar(sm, cax=cax1)
    cbar.outline.set_edgecolor('black')
    cbar.outline.set_linewidth(1)
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    cbar.ax.tick_params(labelsize=CBAR_FONTSIZE)
    cbar.set_ticklabels([
        f'{base_female_mean:.0f}',
        f'{base_female_mean / 2:.0f}',
        f'{WEEKS_MAX}\n0',   # 中点刻度：上方为周数标尺上限 1040，下方为雌蚊数标尺下限 0
        '520',
        '1'
    ])
    # 中点处的两行标签：左对齐，并在 1040 与 0 之间留出一点空隙
    for lbl in cbar.ax.get_yticklabels():
        if lbl.get_text() == f'{WEEKS_MAX}\n0':
            lbl.set_verticalalignment('center')
            lbl.set_horizontalalignment('left')
            lbl.set_multialignment('left')
            lbl.set_linespacing(1.45)
    cbar.ax.text(-3.0, 1.04, 'Weeks to elimination', ha='left', va='bottom',
                 transform=cbar.ax.transAxes, fontsize=CBAR_FONTSIZE, clip_on=False)
    cbar.ax.text(-4.0, -0.04, 'Average Fertile Females', ha='left', va='top',
                 transform=cbar.ax.transAxes, fontsize=CBAR_FONTSIZE, clip_on=False)

    # Vertical category labels on the right side of the colorbar (upper / lower half)
    # Position them right next to the colorbar tick numbers so they sit closer to the bar.
    fig1.canvas.draw()
    tick_right = max(
        fig1.transFigure.inverted().transform((t.get_window_extent(fig1.canvas.get_renderer()).x1, 0))[0]
        for t in cbar.ax.get_yticklabels() if t.get_text()
    )
    vlabel_x = tick_right + 0.018
    fig1.text(vlabel_x, 0.71, 'Successful elimination', rotation=90, ha='center', va='center',
              fontsize=CBAR_FONTSIZE)
    fig1.text(vlabel_x, 0.29, 'Population persistence', rotation=90, ha='center', va='center',
              fontsize=CBAR_FONTSIZE)

    fig1.savefig(os.path.join(EXP_DATA_DIR, "heatmap_metrics_v4_rdbu.png"), dpi=300)
    plt.close(fig1)
    print("✅ heatmap_metrics_v4_rdbu.png 已保存")

    # ---------- 图2：New Infections ----------
    fig2 = plt.figure(figsize=FIG_SIZE)
    ax2 = fig2.add_axes(HEATMAP_RECT)
    cax2 = fig2.add_axes(CBAR_RECT)

    inf_matrix = np.zeros((len(fits), len(convs)))
    for i, f in enumerate(fits):
        for j, c in enumerate(convs):
            data = results.get((c, f), None)
            inf_matrix[i, j] = np.mean(data['infections']) if data else 0

    base_cmap = plt.cm.YlOrBr
    custom_nodes = {
        'red': [(0.0, base_cmap(0.0)[0], base_cmap(0.0)[0]), (0.2, base_cmap(0.8)[0], base_cmap(0.8)[0]),
                (1.0, base_cmap(1.0)[0], base_cmap(1.0)[0])],
        'green': [(0.0, base_cmap(0.0)[1], base_cmap(0.0)[1]), (0.2, base_cmap(0.8)[1], base_cmap(0.8)[1]),
                  (1.0, base_cmap(1.0)[1], base_cmap(1.0)[1])],
        'blue': [(0.0, base_cmap(0.0)[2], base_cmap(0.0)[2]), (0.2, base_cmap(0.8)[2], base_cmap(0.8)[2]),
                 (1.0, base_cmap(1.0)[2], base_cmap(1.0)[2])]
    }
    distorted_cmap = LinearSegmentedColormap('DistortedYlOrBr', custom_nodes)

    sns.heatmap(
        inf_matrix,
        xticklabels=convs,
        yticklabels=fits,
        ax=ax2,
        cmap=distorted_cmap,
        annot=True,
        fmt=".0f",
        vmin=0,
        vmax=7000,
        linewidths=0.5,
        linecolor='white',
        edgecolor='black',
        annot_kws={"size": TEXT_FONTSIZE},
        cbar_ax=cax2,
        square=True
    )
    cbar2 = ax2.collections[0].colorbar
    cbar2.outline.set_edgecolor('black')
    cbar2.outline.set_linewidth(1)
    cbar2.ax.tick_params(labelsize=CBAR_FONTSIZE)
    cax2.set_position(CBAR_RECT)

    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    ax2.set_xlabel(FIG2_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_ylabel(FIG2_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_title(FIG2_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)

    ax2.set_xticks(np.arange(len(convs)) + 0.5)
    ax2.set_xticklabels(convs, fontsize=TICK_FONTSIZE)
    ax2.set_yticks(np.arange(len(fits)) + 0.5)
    ax2.set_yticklabels([format_scientific_label(f) for f in fits], fontsize=TICK_FONTSIZE, rotation=0)
    ax2.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig2.savefig(os.path.join(EXP_DATA_DIR, "heatmap_infections_v3.png"), dpi=300)
    plt.close(fig2)
    print("✅ heatmap_infections_v3.png 已保存")

    # ---------- 图3：Annual New Infections (Last 10 Years) ----------
    fig3 = plt.figure(figsize=FIG_SIZE)
    ax3 = fig3.add_axes(HEATMAP_RECT)
    cax3 = fig3.add_axes(CBAR_RECT)

    late_inf_matrix = np.zeros((len(fits), len(convs)))
    for i, f in enumerate(fits):
        for j, c in enumerate(convs):
            data = results.get((c, f), None)
            late_inf_matrix[i, j] = np.mean(data['late_annual_infections']) if data else 0

    sns.heatmap(
        late_inf_matrix,
        xticklabels=convs,
        yticklabels=fits,
        ax=ax3,
        cmap='bone_r',
        annot=True,
        fmt=".0f",
        vmin=0,
        vmax=300,
        linewidths=0.5,
        linecolor='white',
        edgecolor='black',
        annot_kws={"size": TEXT_FONTSIZE},
        cbar_ax=cax3,
        square=True
    )
    cbar3 = ax3.collections[0].colorbar
    cbar3.outline.set_edgecolor('black')
    cbar3.outline.set_linewidth(1)
    cbar3.ax.tick_params(labelsize=CBAR_FONTSIZE)
    cax3.set_position(CBAR_RECT)

    for spine in ax3.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    ax3.set_xlabel(FIG3_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax3.set_ylabel(FIG3_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax3.set_title(FIG3_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)

    ax3.set_xticks(np.arange(len(convs)) + 0.5)
    ax3.set_xticklabels(convs, fontsize=TICK_FONTSIZE)
    ax3.set_yticks(np.arange(len(fits)) + 0.5)
    ax3.set_yticklabels([format_scientific_label(f) for f in fits], fontsize=TICK_FONTSIZE, rotation=0)
    ax3.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig3.savefig(os.path.join(EXP_DATA_DIR, "heatmap_late_annual_infections.png"), dpi=300)
    plt.close(fig3)
    print("✅ heatmap_late_annual_infections.png 已保存")


def draw_line_plots():
    """绘制 F1CD 的 2 张折线图：DR+R1 与 Fertile Female Number"""
    file_list = glob.glob(os.path.join(EXP_DATA_DIR, "sup_with_r1_*.xlsx"))
    target_files = {(conv, r1): [] for conv, r1, _ in LINE_PLOT_PARAMS}

    for file in file_list:
        conv, r1 = parse_experiment_params(file)
        if conv is None:
            continue
        for target_conv, target_r1, _ in LINE_PLOT_PARAMS:
            if np.isclose(conv, target_conv) and np.isclose(r1, target_r1):
                target_files[(target_conv, target_r1)].append(file)
                break

    replicate_styles = {
        'DR': (15, (4, 2)),
        'R1': (0, (1, 2)),
        'Fertile Female Number': (0, (6, 2, 1, 2)),
    }
    column_map = {
        'DR': 15,
        'R1': 16,
        'Fertile Female Number': 3,
    }

    # ---------- 图4：DR + R1 ----------
    fig1 = plt.figure(figsize=FIG_SIZE)
    ax1 = fig1.add_axes(LINE_PLOT_RECT)

    for conv, r1, colors in LINE_PLOT_PARAMS:
        files = sorted(target_files[(conv, r1)])
        replicate_series = {'DR': [], 'R1': []}

        for file in files:
            df = pd.read_excel(file, header=0)

            max_gen_val = df.iloc[:, 0].max()
            if max_gen_val < MAX_GEN:
                continue
            final_gen_row = df[df.iloc[:, 0] == MAX_GEN]
            if not final_gen_row.empty:
                dr_val = final_gen_row.iloc[0, 15]
                r1_val = final_gen_row.iloc[0, 16]
                if dr_val == 0 and r1_val == 0:
                    continue

            x = df.iloc[:, 0]

            for name in ['DR', 'R1']:
                y = df.iloc[:, column_map[name]]
                ax1.plot(
                    x, y,
                    color=colors[name],
                    linewidth=0.55,
                    alpha=0.22,
                    linestyle=replicate_styles[name]
                )
                replicate_series[name].append(pd.Series(y.to_numpy(), index=x.to_numpy()))

        for name in ['DR', 'R1']:
            series_list = replicate_series[name]
            if not series_list:
                continue
            mean_series = pd.concat(series_list, axis=1).mean(axis=1).sort_index()
            ax1.plot(
                mean_series.index, mean_series.values,
                color=colors[name],
                linewidth=2.2,
                alpha=0.95,
                linestyle='-'
            )

    ax1.set_xlabel('Generation', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_ylabel('DR / R1', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_title('DR and R1', fontsize=TITLE_FONTSIZE, fontweight='bold', pad=20)
    ax1.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    ax1.grid(True, color='0.85', linewidth=0.6)
    for spine in ax1.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    param_handles = []
    for conv, r1, colors in LINE_PLOT_PARAMS:
        param_handles.append(
            Line2D([0], [0], color=colors['DR'], linewidth=2.2,
                   label=f'DR ({conv:g}, {format_scientific_label(r1)})')
        )
        param_handles.append(
            Line2D([0], [0], color=colors['R1'], linewidth=2.2,
                   label=f'R1 ({conv:g}, {format_scientific_label(r1)})')
        )
    style_handles = [
        Line2D([0], [0], color='black', linewidth=0.8, linestyle=replicate_styles['DR'], label='DR replicates'),
        Line2D([0], [0], color='black', linewidth=0.8, linestyle=replicate_styles['R1'], label='R1 replicates'),
        Line2D([0], [0], color='black', linewidth=2.2, linestyle='-', label='Mean'),
    ]
    ax1.legend(
        handles=param_handles + style_handles,
        loc='upper center',
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        frameon=False,
        fontsize=TICK_FONTSIZE - 2
    )

    fig1.subplots_adjust(bottom=0.25)
    fig1.savefig(os.path.join(EXP_DATA_DIR, "line_dr_r1.png"), dpi=300)
    plt.close(fig1)
    print("✅ line_dr_r1.png 已保存")

    # ---------- 图5：Fertile Female Number ----------
    fig2 = plt.figure(figsize=FIG_SIZE)
    ax2 = fig2.add_axes(LINE_PLOT_RECT)

    for conv, r1, colors in LINE_PLOT_PARAMS:
        files = sorted(target_files[(conv, r1)])
        female_series_list = []

        for file in files:
            df = pd.read_excel(file, header=0)

            max_gen_val = df.iloc[:, 0].max()
            if max_gen_val < MAX_GEN:
                continue
            final_gen_row = df[df.iloc[:, 0] == MAX_GEN]
            if not final_gen_row.empty:
                dr_val = final_gen_row.iloc[0, 15]
                r1_val = final_gen_row.iloc[0, 16]
                if dr_val == 0 and r1_val == 0:
                    continue

            x = df.iloc[:, 0]
            y = df.iloc[:, column_map['Fertile Female Number']]
            ax2.plot(
                x, y,
                color=colors['Fertile Female Number'],
                linewidth=0.55,
                alpha=0.22,
                linestyle=replicate_styles['Fertile Female Number']
            )
            female_series_list.append(pd.Series(y.to_numpy(), index=x.to_numpy()))

        if female_series_list:
            mean_series = pd.concat(female_series_list, axis=1).mean(axis=1).sort_index()
            ax2.plot(
                mean_series.index, mean_series.values,
                color=colors['Fertile Female Number'],
                linewidth=2.2,
                alpha=0.95,
                linestyle='-'
            )

    ax2.set_xlabel('Generation', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_ylabel('Fertile Female Number', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_title('Fertile Female Number', fontsize=TITLE_FONTSIZE, fontweight='bold', pad=20)
    ax2.tick_params(axis='both', labelsize=TICK_FONTSIZE)
    ax2.grid(True, color='0.85', linewidth=0.6)
    for spine in ax2.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    param_handles2 = [
        Line2D([0], [0], color=colors['Fertile Female Number'], linewidth=2.2,
               label=f'{conv:g}, {format_scientific_label(r1)}')
        for conv, r1, colors in LINE_PLOT_PARAMS
    ]
    style_handles2 = [
        Line2D([0], [0], color='black', linewidth=0.8,
               linestyle=replicate_styles['Fertile Female Number'], label='Replicates'),
        Line2D([0], [0], color='black', linewidth=2.2, linestyle='-', label='Mean'),
    ]
    ax2.legend(
        handles=param_handles2 + style_handles2,
        loc='upper center',
        bbox_to_anchor=(0.5, 0),
        ncol=3,
        frameon=False,
        fontsize=TICK_FONTSIZE - 2
    )

    fig2.subplots_adjust(bottom=0.18)
    fig2.savefig(os.path.join(EXP_DATA_DIR, "line_fertile_female.png"), dpi=300)
    plt.close(fig2)
    print("✅ line_fertile_female.png 已保存")


# ======================== F1EF 图表 ========================

def draw_ef_plots(ef_grouped):
    """绘制 F1EF 的 2 张热力图。
    修改：infections_threshold_heatmap.png 中 success rate >= 0.9 的格子留白。
    """
    plot1_data, plot2_data = [], []
    for (dr, r1), data in ef_grouped.items():
        total_reps = data['total_replicates']
        valid_reps = data['valid_replicates']

        success_rate = data['success_count'] / total_reps
        plot1_data.append({
            'Drive rate': dr,
            'R1 Rate': r1,
            'Success Rate': success_rate
        })

        if valid_reps == 0:
            avg_years_below = np.nan
        else:
            avg_years_below = data['valid_years_below_threshold'] / valid_reps

        plot2_data.append({
            'Drive rate': dr,
            'R1 Rate': r1,
            'Avg Years Below Threshold': avg_years_below
        })

    df_plot1 = pd.DataFrame(plot1_data).pivot(index='R1 Rate', columns='Drive rate', values='Success Rate')
    df_plot2 = pd.DataFrame(plot2_data).pivot(index='R1 Rate', columns='Drive rate', values='Avg Years Below Threshold')

    # ---- 构建 mask：success rate >= 0.9 的格子不展示 ----
    mask = pd.DataFrame(False, index=df_plot2.index, columns=df_plot2.columns)
    for i, r1_val in enumerate(df_plot2.index):
        for j, dr_val in enumerate(df_plot2.columns):
            if r1_val in df_plot1.index and dr_val in df_plot1.columns:
                sr = df_plot1.loc[r1_val, dr_val]
                if pd.notna(sr) and sr >= 0.9:
                    mask.iloc[i, j] = True

    def save_heatmap(df, title, filename, cmap, mask_df=None, vmin=None, vmax=None, cbar_ticks=None):
        x_values = list(df.columns)
        y_values = list(df.index)

        fig = plt.figure(figsize=FIG_SIZE)
        ax = fig.add_axes(HEATMAP_RECT)
        cax = fig.add_axes(CBAR_RECT)

        sns.heatmap(
            df,
            xticklabels=x_values,
            yticklabels=y_values,
            ax=ax,
            cmap=cmap,
            annot=True,
            fmt=".2f",
            vmin=vmin,
            vmax=vmax,
            mask=mask_df,
            linewidths=0.5,
            linecolor='white',
            edgecolor='black',
            annot_kws={"size": TEXT_FONTSIZE},
            cbar_ax=cax,
            square=True
        )

        cbar = ax.collections[0].colorbar
        cbar.outline.set_edgecolor('black')
        cbar.outline.set_linewidth(1)
        cbar.ax.tick_params(labelsize=CBAR_FONTSIZE)
        if cbar_ticks is not None:
            cbar.set_ticks(cbar_ticks)
            cbar.set_ticklabels([f'{t:g}' for t in cbar_ticks])
        cax.set_position(CBAR_RECT)

        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1)
            spine.set_edgecolor('black')

        ax.set_xlabel('Drive Conversion Rate', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
        ax.set_ylabel('Fraction Functional Resistance', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
        ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)

        ax.set_xticks(np.arange(len(x_values)) + 0.5)
        ax.set_xticklabels(x_values, fontsize=TICK_FONTSIZE)
        ax.set_yticks(np.arange(len(y_values)) + 0.5)
        ax.set_yticklabels([format_scientific_label(y) for y in y_values], fontsize=TICK_FONTSIZE, rotation=0)
        ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

        fig.savefig(os.path.join(EXP_DATA_DIR, filename), dpi=300)
        plt.close(fig)
        print(f"✅ {filename} 已保存")

    # 图6：Population Elimination Rate（无 mask）
    save_heatmap(df_plot1, 'Population Elimination Rate',
                 'success_rate_heatmap.png', 'YlGnBu')

    # 图7：Avg Years Below Threshold（mask 掉 success rate >= 0.9 的格子）
    save_heatmap(df_plot2, 'Avg Years with Infections < 10% of Baseline',
                 'infections_threshold_heatmap.png', 'OrRd', mask_df=mask, vmin=0, vmax=20,
                 cbar_ticks=YEARS_CBAR_TICKS)


# ======================== Replicate 数量热图 ========================

def draw_replicate_count_heatmap(ef_grouped):
    """绘制每个参数组的 replicate 数量热图"""
    plot_data = []
    for (dr, r1), data in ef_grouped.items():
        plot_data.append({
            'Drive rate': dr,
            'R1 Rate': r1,
            'Replicates': data['total_replicates']
        })

    df = pd.DataFrame(plot_data).pivot(index='R1 Rate', columns='Drive rate', values='Replicates')
    x_values = list(df.columns)
    y_values = list(df.index)

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes(HEATMAP_RECT)
    cax = fig.add_axes(CBAR_RECT)

    sns.heatmap(
        df,
        xticklabels=x_values,
        yticklabels=y_values,
        ax=ax,
        cmap='Blues',
        annot=True,
        fmt=".0f",
        linewidths=0.5,
        linecolor='white',
        edgecolor='black',
        annot_kws={"size": TEXT_FONTSIZE + 2},
        cbar_ax=cax,
        square=True
    )

    cbar = ax.collections[0].colorbar
    cbar.outline.set_edgecolor('black')
    cbar.outline.set_linewidth(1)
    cbar.ax.tick_params(labelsize=CBAR_FONTSIZE)
    cax.set_position(CBAR_RECT)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    ax.set_xlabel('Drive Conversion Rate', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax.set_ylabel('Fraction Functional Resistance', fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax.set_title('Number of Replicates', fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)

    ax.set_xticks(np.arange(len(x_values)) + 0.5)
    ax.set_xticklabels(x_values, fontsize=TICK_FONTSIZE)
    ax.set_yticks(np.arange(len(y_values)) + 0.5)
    ax.set_yticklabels([format_scientific_label(y) for y in y_values], fontsize=TICK_FONTSIZE, rotation=0)
    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig.savefig(os.path.join(EXP_DATA_DIR, "heatmap_replicate_count.png"), dpi=300)
    plt.close(fig)
    print("✅ heatmap_replicate_count.png 已保存")


# ======================== F1EF 详细统计输出 ========================

def print_ef_statistics(ef_grouped):
    """输出 F1EF 风格的详细统计"""
    print("\n" + "=" * 30)
    print("实验组详细统计数据 (过滤条件升级版):")
    print("=" * 30)

    for (dr, r1), data in ef_grouped.items():
        total_reps = data['total_replicates']
        valid_reps = data['valid_replicates']
        avg_annual_sums = data['annual_sums_accumulator'] / total_reps
        overall_avg_total_infections = avg_annual_sums.sum()

        print(f"\n参数组: Drive Rate = {dr}, R1 Rate = {r1}")
        print(f"总样本数 (Total Replicates): {total_reps}")
        print(f"成功压制率 (Success Rate): {data['success_count'] / total_reps:.2f}")
        print(f"全周期总感染均值: {overall_avg_total_infections:.2f}")

        if valid_reps > 0:
            print(f"有效分析样本数 (未消灭且无Drive loss): {valid_reps}")
            print(f"有效样本总达标年数: {data['valid_years_below_threshold']} / {valid_reps * TOTAL_YEARS}")
            print(f"每个有效样本平均达标年数: {data['valid_years_below_threshold'] / valid_reps:.2f} 年")
        else:
            print("有效分析样本数: 0 (全部发生 Elimination 或 Drive Loss，热图已自动留白)")


# ======================== 主入口 ========================

if __name__ == "__main__":
    # 1. 计算两种 Baseline
    print("=" * 50)
    print("正在计算 F1CD Baseline 均值...")
    calculated_female_mean, calculated_inf_mean = calculate_baseline_means()
    print(f"✅ F1CD Baseline: Fertile Female 均值 = {calculated_female_mean:.2f}, "
          f"Native Infections 均值 = {calculated_inf_mean:.2f}")

    print("\n正在计算 F1EF Baseline 年均感染数...")
    _, ef_threshold = calculate_baseline_annual_avg()

    # 2. 统一处理实验数据
    print("\n正在统一处理实验组数据...")
    cd_results, actual_max, ef_grouped = process_all_data(ef_threshold)

    if cd_results is None or ef_grouped is None:
        print("❌ 未找到实验数据，退出。")
        exit(1)

    # 3. 绘制 F1CD 图表（图1-5）
    print("\n" + "=" * 50)
    print("绘制 F1CD 图表...")
    draw_cd_plots(cd_results, actual_max, calculated_female_mean, calculated_inf_mean)
    draw_line_plots()

    # 4. 绘制 F1EF 图表（图6-7）
    print("\n绘制 F1EF 图表...")
    draw_ef_plots(ef_grouped)

    # 5. 绘制 Replicate 数量热图（图8）
    print("\n绘制 Replicate 数量热图...")
    draw_replicate_count_heatmap(ef_grouped)

    # 6. 输出 F1EF 详细统计
    print_ef_statistics(ef_grouped)

    print("\n🎉 全部 7 张图表绘制完成！")
    print("注意：infections_threshold_heatmap.png 中 success rate >= 0.9 的格子已留白。")
