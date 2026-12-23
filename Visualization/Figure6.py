import os
import re
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

BASE_DATA_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

MAX_GEN = 1055
YEARS_CBAR_TICKS = [0, 4, 8, 12, 16, 20]
YEAR_START = 16
WEEKS_PER_YEAR = 52
TOTAL_YEARS = 20
LAST_N_WEEKS = 520

THRESHOLD_PCT = 0.10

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



def format_scientific_label(value):
    v = float(value)
    if not np.isfinite(v) or v == 0:
        return np.format_float_positional(v, trim='-')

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
    return sorted([
        os.path.join(EXP_DATA_DIR, f) for f in os.listdir(EXP_DATA_DIR)
        if f.startswith(f'mod_{prefix}_') and f.endswith('.xlsx')
    ])


def save_heatmap(plot_data, value_col, title, filename, cmap, fmt, vmin=None, vmax=None, cbar_ticks=None):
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
    config = TYPE_CONFIG[prefix]
    exp_files = find_exp_files(prefix)

    if not exp_files:
        print(f"未找到前缀为 mod_{prefix}_ 的实验文件，跳过该组。")
        return

    threshold = global_base_avg * THRESHOLD_PCT

    raw_metrics = {}

    print(f"\n正在处理 {len(exp_files)} 个 {config['full_name']} 实验文件...")

    for f in exp_files:
        fitness, r1 = get_params(f, prefix)
        if fitness is None:
            continue

        key = (fitness, r1)
        if key not in raw_metrics:
            raw_metrics[key] = {
                'success_count': 0,
                'total_replicates': 0,
                'valid_replicates': 0,
                'valid_years_below_threshold': 0,
                'annual_sums_accumulator': np.zeros(TOTAL_YEARS),
                'total_infections_list': [],
                'antibody_freq_list': [],
                'antibody_carrier_list': []
            }

        df = pd.read_excel(f, header=0)

        max_gen_val = df.iloc[:, 0].max()
        is_success = 1 if max_gen_val < MAX_GEN else 0
        raw_metrics[key]['success_count'] += is_success
        raw_metrics[key]['total_replicates'] += 1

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

        raw_metrics[key]['annual_sums_accumulator'] += np.array(file_annual_sums)

        if is_success == 0 and not is_drive_loss:
            raw_metrics[key]['valid_replicates'] += 1
            replicate_years_below = sum(1 for s in file_annual_sums if s < threshold)
            raw_metrics[key]['valid_years_below_threshold'] += replicate_years_below

        raw_metrics[key]['total_infections_list'].append(native_infections.sum())

        last_520 = df.iloc[-LAST_N_WEEKS:]
        col_d = last_520.iloc[:, 3]
        col_e = last_520.iloc[:, 4]

        avg_freq = ((2 * col_d + col_e) / 2).mean()
        avg_carrier = (col_d + col_e).mean()

        raw_metrics[key]['antibody_freq_list'].append(avg_freq)
        raw_metrics[key]['antibody_carrier_list'].append(avg_carrier)

    plot_success_data = []
    plot_years_below_data = []
    plot_threshold_data = []
    plot_infections_data = []
    plot_freq_data = []
    plot_carrier_data = []

    print(f"\n--- {config['full_name']} 统计细节 ---")
    for (fitness, r1), data in raw_metrics.items():
        total_reps = data['total_replicates']
        valid_reps = data['valid_replicates']

        base_node = {'Drive Homozygote Fitness': fitness, 'R1 Rate': r1}

        success_rate = data['success_count'] / total_reps
        plot_success_data.append({**base_node, 'Success Rate': success_rate})

        if valid_reps == 0:
            avg_years_below = np.nan
        else:
            avg_years_below = data['valid_years_below_threshold'] / valid_reps
        plot_years_below_data.append({**base_node, 'Avg Years Below Threshold': avg_years_below})

        avg_annual_sums = data['annual_sums_accumulator'] / total_reps
        years_below = np.sum(avg_annual_sums < threshold)
        below_rate = years_below / TOTAL_YEARS
        plot_threshold_data.append({**base_node, 'Below Threshold Rate': below_rate})

        mean_total_inf = np.mean(data['total_infections_list'])
        plot_infections_data.append({**base_node, 'Mean Total Infections': mean_total_inf})

        mean_freq = np.mean(data['antibody_freq_list'])
        mean_carrier = np.mean(data['antibody_carrier_list'])
        plot_freq_data.append({**base_node, 'Cargo frequency': mean_freq})
        plot_carrier_data.append({**base_node, 'Antibody Carrier': mean_carrier})

        print(
            f"  [Fitness={fitness}, R1={r1}] "
            f"样本数: {total_reps} | "
            f"压制成功率: {success_rate:.2%} | "
            f"有效样本数: {valid_reps} | "
            f"跌破阈值年份占比: {below_rate:.2%} | "
            f"平均总感染: {mean_total_inf:.2f}"
        )

    distorted_cmap = create_distorted_cmap()
    inf_vmax = max(d['Mean Total Infections'] for d in plot_infections_data) if plot_infections_data else None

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
