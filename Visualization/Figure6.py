import os
import re
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ================= 配置区域 =================
BASE_DATA_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_GEN = 1055
# 图 "Avg Years with Infections < 10% of Baseline" 的 colorbar 刻度（整数，单位：年）
YEARS_CBAR_TICKS = [0, 4, 8, 12, 16, 20]
YEAR_START = 16
WEEKS_PER_YEAR = 52
TOTAL_YEARS = 20
LAST_N_WEEKS = 520

THRESHOLD_PCT = 0.10  # Baseline 的 10% 作为低感染阈值

FIG_SIZE = (15, 10)
HEATMAP_RECT = [0.10, 0.14, 0.72, 0.76]
CBAR_RECT = [0.75, 0.08, 0.03, 0.84]

TITLE_FONTSIZE = 25
LABEL_FONTSIZE = 25
TICK_FONTSIZE = 18
TEXT_FONTSIZE = 16
CBAR_FONTSIZE = 20
TITLE_PAD = 30

TYPE_CONFIG = {
    'hs': {'subtitle': 'haplosufficient', 'full_name': 'Haplosufficient'},
    'hl': {'subtitle': 'haplolethal', 'full_name': 'Haplolethal'}
}

# ===========================================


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


def get_params(filename, prefix):
    """从文件名中提取 drive homozygote fitness 和 R1 rate"""
    base_name = os.path.basename(filename)
    pattern = rf'mod_{prefix}_([\d\.eE\-\+]+)_([\d\.eE\-\+]+)_'
    match = re.search(pattern, base_name)
    if match:
        try:
            return float(match.group(1)), float(match.group(2))
        except ValueError:
            return None, None
    return None, None


def get_baseline_avg():
    """计算 Baseline 每年总感染数的全局均值"""
    if not os.path.exists(BASE_DATA_DIR):
        print(f"错误: 未找到 Baseline 路径 {BASE_DATA_DIR}")
        return None

    base_files = [f for f in os.listdir(BASE_DATA_DIR) if f.endswith('.xlsx')]
    if not base_files:
        print("错误: Baseline 文件夹内无 .xlsx 文件")
        return None

    all_baseline_annual_sums = []
    print(f"正在处理 {len(base_files)} 个 Baseline 文件计算全球基准...")

    for f in base_files:
        df = pd.read_excel(os.path.join(BASE_DATA_DIR, f), header=0)
        native_infections = df.iloc[:, 6] - df.iloc[:, 12]

        for year in range(TOTAL_YEARS):
            start_idx = YEAR_START + year * WEEKS_PER_YEAR - 1
            end_idx = start_idx + WEEKS_PER_YEAR
            year_data = native_infections.iloc[start_idx:end_idx]
            if not year_data.empty:
                all_baseline_annual_sums.append(year_data.sum())

    avg_val = np.mean(all_baseline_annual_sums)
    print(f"[基准确认] Baseline 平均每年总感染数: {avg_val:.2f} "
          f"({THRESHOLD_PCT*100:.0f}% 阈值: {avg_val * THRESHOLD_PCT:.2f})")
    return avg_val


def create_distorted_cmap():
    """为感染总数热力图创建非均匀颜色映射，增强低值区域对比度"""
    base_cmap = plt.cm.YlOrBr
    custom_nodes = {
        'red': [(0.0, base_cmap(0.0)[0], base_cmap(0.0)[0]),
                (0.2, base_cmap(0.8)[0], base_cmap(0.8)[0]),
                (1.0, base_cmap(1.0)[0], base_cmap(1.0)[0])],
        'green': [(0.0, base_cmap(0.0)[1], base_cmap(0.0)[1]),
                  (0.2, base_cmap(0.8)[1], base_cmap(0.8)[1]),
                  (1.0, base_cmap(1.0)[1], base_cmap(1.0)[1])],
        'blue': [(0.0, base_cmap(0.0)[2], base_cmap(0.0)[2]),
                 (0.2, base_cmap(0.8)[2], base_cmap(0.8)[2]),
                 (1.0, base_cmap(1.0)[2], base_cmap(1.0)[2])]
    }
    return LinearSegmentedColormap('DistortedYlOrBr', custom_nodes)


def find_exp_files(prefix):
    """查找指定前缀的实验数据文件（仅当前文件夹，不包含子目录）"""
    return sorted([
        os.path.join(EXP_DATA_DIR, f) for f in os.listdir(EXP_DATA_DIR)
        if f.startswith(f'mod_{prefix}_') and f.endswith('.xlsx')
    ])


def save_heatmap(plot_data, value_col, title, filename, cmap, fmt, vmin=None, vmax=None, cbar_ticks=None):
    """通用热力图保存函数（手动构建矩阵，比 pivot 更稳健）"""
    df_raw = pd.DataFrame(plot_data)
    if df_raw.empty:
        print(f"  [跳过] {filename}: 无数据")
        return

    r1_vals = sorted(set(d['R1 Rate'] for d in plot_data))
    fit_vals = sorted(set(d['Drive Homozygote Fitness'] for d in plot_data))
    matrix = np.full((len(r1_vals), len(fit_vals)), np.nan)

    for d in plot_data:
        i = r1_vals.index(d['R1 Rate'])
        j = fit_vals.index(d['Drive Homozygote Fitness'])
        matrix[i, j] = d[value_col]

    fig = plt.figure(figsize=FIG_SIZE)
    ax = fig.add_axes(HEATMAP_RECT)
    cax = fig.add_axes(CBAR_RECT)

    sns.heatmap(
        matrix,
        xticklabels=fit_vals,
        yticklabels=r1_vals,
        ax=ax,
        cmap=cmap,
        annot=True,
        fmt=fmt,
        vmin=vmin,
        vmax=vmax,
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
    # 裁掉落在 vmin/vmax 之外的刻度：seaborn 自动定标时会生成范围外的整刻度(如 0.0/1.0)，
    # 其标签会被画到 colorbar 轴外甚至画布外
    lo, hi = cbar.norm.vmin, cbar.norm.vmax
    if cbar_ticks is not None:
        cbar.set_ticks(cbar_ticks)
        cbar.set_ticklabels([f'{t:g}' for t in cbar_ticks])
    else:
        cbar.set_ticks([t for t in cbar.get_ticks() if lo - 1e-9 <= t <= hi + 1e-9])
    cax.set_position(CBAR_RECT)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_edgecolor('black')

    ax.set_title(title, fontsize=TITLE_FONTSIZE, fontweight='bold', pad=TITLE_PAD)
    ax.set_xlabel("Drive Homozygote Fitness", fontsize=LABEL_FONTSIZE, labelpad=10)
    ax.set_ylabel("Fraction Functional Resistance", fontsize=LABEL_FONTSIZE, labelpad=10)

    ax.set_xticks(np.arange(len(fit_vals)) + 0.5)
    ax.set_xticklabels(fit_vals, fontsize=TICK_FONTSIZE)
    ax.set_yticks(np.arange(len(r1_vals)) + 0.5)
    ax.set_yticklabels([format_scientific_label(y) for y in r1_vals], fontsize=TICK_FONTSIZE, rotation=0)
    ax.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig.savefig(os.path.join(EXP_DATA_DIR, filename), dpi=300)
    plt.close(fig)
    print(f"  已保存图表: {filename}")


def run_integrated_analysis(prefix, global_base_avg):
    """
    对指定前缀（hs / hl）的实验数据执行完整分析，包括：
      - F1EF 指标: 压制成功率、排除 Drive loss 后的低感染年数
      - F5ABC 指标: 跌破阈值年份占比、平均总感染数、抗体频率、抗体携带率
    """
    config = TYPE_CONFIG[prefix]
    exp_files = find_exp_files(prefix)

    if not exp_files:
        print(f"未找到前缀为 mod_{prefix}_ 的实验文件，跳过该组。")
        return

    threshold = global_base_avg * THRESHOLD_PCT

    # ---------- 聚合数据结构 ----------
    # raw_metrics 同时容纳 F1EF 和 F5ABC 所需的原始统计量
    raw_metrics = {}

    print(f"\n正在处理 {len(exp_files)} 个 {config['full_name']} 实验文件...")

    for f in exp_files:
        fitness, r1 = get_params(f, prefix)
        if fitness is None:
            continue

        key = (fitness, r1)
        if key not in raw_metrics:
            raw_metrics[key] = {
                # ---- F1EF 字段 ----
                'success_count': 0,           # 消灭成功次数
                'total_replicates': 0,
                'valid_replicates': 0,         # 未消灭且无 Drive loss 的样本数
                'valid_years_below_threshold': 0,  # 有效样本中低于阈值的总年份数
                # ---- F5ABC 字段 ----
                'annual_sums_accumulator': np.zeros(TOTAL_YEARS),
                'total_infections_list': [],
                'antibody_freq_list': [],
                'antibody_carrier_list': []
            }

        df = pd.read_excel(f, header=0)

        # ========== F1EF: 压制/消灭判定 ==========
        max_gen_val = df.iloc[:, 0].max()
        is_success = 1 if max_gen_val < MAX_GEN else 0
        raw_metrics[key]['success_count'] += is_success
        raw_metrics[key]['total_replicates'] += 1

        # F1EF: Drive loss 判定（仅在未消灭的样本中检查）
        is_drive_loss = False
        if is_success == 0:
            final_gen_row = df[df.iloc[:, 0] == MAX_GEN]
            if not final_gen_row.empty:
                dr_val = final_gen_row.iloc[0, 15]   # 第 P 列 (dr)
                r1_val = final_gen_row.iloc[0, 16]   # 第 Q 列 (R1)
                if dr_val == 0 and r1_val == 0:
                    is_drive_loss = True

        # ========== 年度感染数计算（F1EF & F5ABC 共用） ==========
        native_infections = df.iloc[:, 13]  # 第 N 列

        file_annual_sums = []
        for year in range(TOTAL_YEARS):
            start = YEAR_START + year * WEEKS_PER_YEAR - 1
            end = start + WEEKS_PER_YEAR
            year_slice = native_infections.iloc[start:end]
            file_annual_sums.append(year_slice.sum() if not year_slice.empty else 0)

        raw_metrics[key]['annual_sums_accumulator'] += np.array(file_annual_sums)

        # F1EF: 有效样本（未消灭且无 Drive loss）的低于阈值年数
        if is_success == 0 and not is_drive_loss:
            raw_metrics[key]['valid_replicates'] += 1
            replicate_years_below = sum(1 for s in file_annual_sums if s < threshold)
            raw_metrics[key]['valid_years_below_threshold'] += replicate_years_below

        # ========== F5ABC: 总感染数与抗体指标 ==========
        raw_metrics[key]['total_infections_list'].append(native_infections.sum())

        last_520 = df.iloc[-LAST_N_WEEKS:]
        col_d = last_520.iloc[:, 3]   # D 列
        col_e = last_520.iloc[:, 4]   # E 列

        avg_freq = ((2 * col_d + col_e) / 2).mean()
        avg_carrier = (col_d + col_e).mean()

        raw_metrics[key]['antibody_freq_list'].append(avg_freq)
        raw_metrics[key]['antibody_carrier_list'].append(avg_carrier)

    # ========== 整理所有图表数据 ==========
    plot_success_data = []        # F1EF: 压制成功率
    plot_years_below_data = []    # F1EF: 排除 Drive loss 后的平均低感染年数
    plot_threshold_data = []      # F5ABC: 跌破阈值年份占比
    plot_infections_data = []     # F5ABC: 平均总感染数
    plot_freq_data = []           # F5ABC: 抗体频率
    plot_carrier_data = []        # F5ABC: 抗体携带率

    print(f"\n--- {config['full_name']} 统计细节 ---")
    for (fitness, r1), data in raw_metrics.items():
        total_reps = data['total_replicates']
        valid_reps = data['valid_replicates']

        base_node = {'Drive Homozygote Fitness': fitness, 'R1 Rate': r1}

        # -- F1EF 指标 1: 压制成功率 --
        success_rate = data['success_count'] / total_reps
        plot_success_data.append({**base_node, 'Success Rate': success_rate})

        # -- F1EF 指标 2: 排除 Elimination & Drive loss 后的平均低感染年数 --
        if valid_reps == 0:
            avg_years_below = np.nan
        else:
            avg_years_below = data['valid_years_below_threshold'] / valid_reps
        plot_years_below_data.append({**base_node, 'Avg Years Below Threshold': avg_years_below})

        # -- F5ABC 指标 1: 跌破阈值年份占比（基于年均值）--
        avg_annual_sums = data['annual_sums_accumulator'] / total_reps
        years_below = np.sum(avg_annual_sums < threshold)
        below_rate = years_below / TOTAL_YEARS
        plot_threshold_data.append({**base_node, 'Below Threshold Rate': below_rate})

        # -- F5ABC 指标 2: 平均总感染数 --
        mean_total_inf = np.mean(data['total_infections_list'])
        plot_infections_data.append({**base_node, 'Mean Total Infections': mean_total_inf})

        # -- F5ABC 指标 3 & 4: 抗体 --
        mean_freq = np.mean(data['antibody_freq_list'])
        mean_carrier = np.mean(data['antibody_carrier_list'])
        plot_freq_data.append({**base_node, 'Cargo frequency': mean_freq})
        plot_carrier_data.append({**base_node, 'Antibody Carrier': mean_carrier})

        # 详细日志
        print(
            f"  [Fitness={fitness}, R1={r1}] "
            f"样本数: {total_reps} | "
            f"压制成功率: {success_rate:.2%} | "
            f"有效样本数: {valid_reps} | "
            f"跌破阈值年份占比: {below_rate:.2%} | "
            f"平均总感染: {mean_total_inf:.2f}"
        )

    # ========== 出图 ==========
    distorted_cmap = create_distorted_cmap()
    inf_vmax = max(d['Mean Total Infections'] for d in plot_infections_data) if plot_infections_data else None

    # --- F1EF 热力图 ---
    save_heatmap(
        plot_success_data, 'Success Rate',
        'Population Elimination Rate (Max Gen < 1055)',
        f"{prefix}_F1_success_rate.png",
        'YlGnBu', ".2f"
    )

    save_heatmap(
        plot_years_below_data, 'Avg Years Below Threshold',
        'Avg Years with Infections < 10% of Baseline',
        f"{prefix}_F1_years_below_threshold.png",
        'OrRd', ".2f", vmin=0, vmax=20, cbar_ticks=YEARS_CBAR_TICKS
    )

    # --- F5ABC 热力图 ---
    save_heatmap(
        plot_threshold_data, 'Below Threshold Rate',
        'Years with Infections < 10% of Baseline',
        f"{prefix}_F5_threshold_rate.png",
        'OrRd', ".2f", vmin=0, vmax=20
    )

    save_heatmap(
        plot_infections_data, 'Mean Total Infections',
        'New Infections (20 Years)',
        f"{prefix}_F5_infections.png",
        distorted_cmap, ".0f", vmax=7000
    )

    save_heatmap(
        plot_freq_data, 'Cargo frequency',
        'Cargo frequency (Last 10 Years)',
        f"{prefix}_F5_antibody_freq.png",
        'viridis', ".3f", vmax=100.0
    )

    save_heatmap(
        plot_carrier_data, 'Antibody Carrier',
        'Cargo Carrier Frequency (Last 10 Years)',
        f"{prefix}_F5_antibody_carrier.png",
        'magma', ".3f"
    )


if __name__ == "__main__":
    global_avg = get_baseline_avg()

    if global_avg is not None:
        for pfx in TYPE_CONFIG:
            run_integrated_analysis(pfx, global_avg)

        print("\n[全部合并任务顺利完成]")
