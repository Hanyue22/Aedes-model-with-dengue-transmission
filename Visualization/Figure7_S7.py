import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats

BURN_IN_WEEKS = 15
WEEKS_PER_YEAR = 52
BURDEN_WINDOW_YEARS = 6

PVALUE_EXCEL_NAME = 'p_values_total_infections_6yr.xlsx'
PVALUE_TEST_POPMEAN = 1.0

BASELINE_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_FILE_PATTERN = "mod_hs_dd_*.xlsx"
USER_INPUT_PARAMS = [0.75, 0.825, 0.9]

COL_FERTILE_FEMALE = 2
COL_NEW_INFECTION = 6
COL_POP_IMMUNITY = 11
COL_INTRO_CASE = 12
COL_EXP_NATIVE = 13

COL_FREQS = {
    'wt': 14,
    'dr': 15,
    'r1': 16,
    'r2': 17,
}

PLOT_STYLE = {
    "color_base_line": 'gray',
    "color_exp_line": 'red',
    "color_exp_scatter": 'navy',
    "color_summary_mean": 'crimson',
    "color_base_bar": 'black',
    "dpi": 300,
}

COMBINED_LABELS = {
    "ylabel_text":   'Annual new cases',
    "ylabel_x":      0.0,
    "ylabel_y":      0.5,
    "ylabel_size":   32,
    "ylabel_weight": 'bold',

    "xlabel_text":   'Year',
    "xlabel_x":      0.5,
    "xlabel_y":      -0.02,
    "xlabel_size":   32,
    "xlabel_weight": 'bold',

    "legend_fontsize": 26,
    "legend_weight":   'bold',
    "legend_ncol":     2,
    "legend_x":        0.69,
    "legend_y":        0.19,

    "figsize":        (22, 20),
    "wspace":         0.2,
    "hspace":         0.45,
    "tick_labelsize": 20,
    "title_fontsize": 32,
}

PANEL3_STYLE = {
    "title_fontsize": 22,
    "label_fontsize": 20,
    "tick_fontsize": 20,
    "legend_fontsize": 19,
    "annot_fontsize": 17,
    "star_fontsize": 19,
    "figsize": (14, 18),
    "title_pad": 16,
    "hspace": 0.4,
    "legend_gap": 0.045,
}



def annual_sum(series):
    usable = series.iloc[BURN_IN_WEEKS:]
    n_years = len(usable) // WEEKS_PER_YEAR
    return np.array([
        usable.iloc[i * WEEKS_PER_YEAR:(i + 1) * WEEKS_PER_YEAR].sum()
        for i in range(n_years)
    ])


def compute_annual_replicates(dfs, col_idx):
    all_reps_annual = []
    for df in dfs:
        weekly_vals = df.iloc[:, col_idx].iloc[BURN_IN_WEEKS:BURN_IN_WEEKS + 20 * WEEKS_PER_YEAR].values
        reshaped = weekly_vals[:20 * WEEKS_PER_YEAR].reshape(20, WEEKS_PER_YEAR)
        all_reps_annual.append(reshaped.sum(axis=1))
    return np.array(all_reps_annual)


def process_annual_cases_reps(reps_array):
    mean_v = np.mean(reps_array, axis=0)
    low_v = np.percentile(reps_array, 10, axis=0)
    high_v = np.percentile(reps_array, 90, axis=0)
    return mean_v, low_v, high_v


def p_to_stars(p):
    if p is None or np.isnan(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


print("📂 正在读取基准组 (Baseline) 数据...")
base_files = [
    f for f in glob.glob(os.path.join(BASELINE_DIR, '*.xlsx'))
    if not os.path.basename(f).startswith('~$')
]
if not base_files:
    raise FileNotFoundError(f"在路径 {BASELINE_DIR} 下没有找到有效的 .xlsx 基准数据文件！")

raw_base_dfs = [pd.read_excel(f, header=0) for f in base_files]

stacked_base = np.stack([df.values for df in raw_base_dfs], axis=0)
mean_base_vals = stacked_base.mean(axis=0)
baseline_s1 = pd.DataFrame(mean_base_vals, columns=raw_base_dfs[0].columns)
baseline_native_weekly_s1 = baseline_s1.iloc[:, COL_NEW_INFECTION] - baseline_s1.iloc[:, COL_INTRO_CASE]
baseline_native_annual_s1 = annual_sum(baseline_native_weekly_s1)

baseline_reps_s1 = compute_annual_replicates(raw_base_dfs, COL_NEW_INFECTION)
baseline_intro_reps = []
for df in raw_base_dfs:
    intro_weekly = df.iloc[:, COL_INTRO_CASE].iloc[BURN_IN_WEEKS:BURN_IN_WEEKS + 20 * WEEKS_PER_YEAR].values
    intro_reshaped = intro_weekly[:20 * WEEKS_PER_YEAR].reshape(20, WEEKS_PER_YEAR)
    baseline_intro_reps.append(intro_reshaped.sum(axis=1))
baseline_intro_reps = np.array(baseline_intro_reps)
baseline_native_reps_s1 = baseline_reps_s1 - baseline_intro_reps
baseline_mean_s1, baseline_low_s1, baseline_high_s1 = process_annual_cases_reps(baseline_native_reps_s1)

baseline_reps_s2 = []
for df_base in raw_base_dfs:
    if len(df_base) >= 1055:
        native_base = df_base.iloc[:, 6] - df_base.iloc[:, 12]
        weekly_vals = native_base.iloc[15:1055].values
        baseline_reps_s2.append(weekly_vals.reshape(20, 52).sum(axis=1))

baseline_reps_s2 = np.array(baseline_reps_s2)
if baseline_reps_s2.size > 0:
    baseline_annual_mean_s2 = np.mean(baseline_reps_s2, axis=0)
    baseline_annual_mean_s2 = np.where(baseline_annual_mean_s2 == 0, 1, baseline_annual_mean_s2)
else:
    baseline_annual_mean_s2 = np.ones(20)
print("✓ 基准组数据流解析完毕。")

print("\n🧪 正在读取实验组数据...")
exp_files = [
    f for f in glob.glob(EXP_FILE_PATTERN)
    if not os.path.basename(f).startswith('~$')
]
if not exp_files:
    raise FileNotFoundError(f"当前工作目录下没有找到匹配 '{EXP_FILE_PATTERN}' 的实验数据文件！")

exp_groups = {}
for f in exp_files:
    m = re.match(r'mod_hs_dd_(\d+\.?\d*)', os.path.basename(f))
    if m:
        param_str = m.group(1)
        exp_groups.setdefault(param_str, []).append(f)

raw_exp_dfs = {}
for param_str, files in exp_groups.items():
    raw_exp_dfs[param_str] = [pd.read_excel(f, header=0) for f in files]
print(f"✓ 成功加载 {len(exp_groups)} 组实验数据文件。")

print("\n🔄 [Pipeline 1] 开始生成各参数独立趋势图及定量分析...")

pipeline1_data = []

for param_str, dfs in sorted(exp_groups.items(), key=lambda x: float(x[0])):
    dd = float(param_str)

    dfs_s1 = raw_exp_dfs[param_str]
    stacked_exp = np.stack([df.values for df in dfs_s1], axis=0)
    mean_exp_vals = stacked_exp.mean(axis=0)
    exp_s1 = pd.DataFrame(mean_exp_vals, columns=dfs_s1[0].columns)

    native_weekly_s1 = exp_s1.iloc[:, COL_EXP_NATIVE]
    native_annual_s1 = annual_sum(native_weekly_s1)
    years_s1 = np.arange(1, len(native_annual_s1) + 1)

    exp_reps_s1 = compute_annual_replicates(dfs_s1, COL_EXP_NATIVE)
    exp_mean_s1, exp_low_s1, exp_high_s1 = process_annual_cases_reps(exp_reps_s1)

    pipeline1_data.append({
        'param_str': param_str,
        'years': years_s1,
        'exp_mean': exp_mean_s1,
        'exp_low': exp_low_s1,
        'exp_high': exp_high_s1,
        'native_annual': native_annual_s1
    })

    fig, ax = plt.subplots(1, 1, figsize=(10, 7), dpi=300, facecolor='w', edgecolor='k')

    ax.fill_between(years_s1, baseline_low_s1, baseline_high_s1,
                    color=PLOT_STYLE["color_base_line"], alpha=0.15,
                    label='Baseline 10-90% Range')
    ax.plot(years_s1, baseline_mean_s1, color=PLOT_STYLE["color_base_line"],
            linestyle='--', marker='x', label='Baseline Average')

    ax.fill_between(years_s1, exp_low_s1, exp_high_s1,
                    color=PLOT_STYLE["color_exp_line"], alpha=0.2,
                    label='Drive 10-90% Range')
    ax.plot(years_s1, exp_mean_s1, color=PLOT_STYLE["color_exp_line"],
            marker='o', linewidth=2, label='Drive Average')

    ax.set_ylabel('Annual new cases', fontsize=14)
    ax.set_xticks(years_s1)
    ax.tick_params(axis='both', labelsize=COMBINED_LABELS["tick_labelsize"])
    ax.set_xlabel('Year', fontsize=14)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.title("Fitness = " + param_str, fontsize=20)
    plt.tight_layout()
    plt.savefig(f"{param_str}.png", dpi=300)
    plt.close(fig)

    delta = native_annual_s1 - baseline_native_annual_s1
    affected = np.where((delta > 0))[0]
    if len(affected) > 0:
        start = years_s1[affected[0]]
        end = years_s1[affected[-1]]
        peak = delta[affected].max()
        print(f"  - Fitness = {param_str}: native cases increase from year {start} to {end}, peak +{peak:.2f}")
    else:
        print(f"  - DD {param_str}: no native case increase relative to baseline")

print("\n🔄 [Pipeline 1.5] 生成3-3-1拼图...")

nrows, ncols = 3, 3
fig_combined, axes = plt.subplots(nrows, ncols, figsize=COMBINED_LABELS["figsize"], dpi=300)
axes_flat = axes.flatten()

for i, data in enumerate(pipeline1_data):
    ax = axes_flat[i]
    years = data['years']

    ax.fill_between(years, baseline_low_s1, baseline_high_s1,
                    color=PLOT_STYLE["color_base_line"], alpha=0.15,
                    label='Baseline 10-90% Range')
    ax.plot(years, baseline_mean_s1, color=PLOT_STYLE["color_base_line"],
            linestyle='--', marker='x', markersize=4, label='Baseline Average')

    ax.fill_between(years, data['exp_low'], data['exp_high'],
                    color=PLOT_STYLE["color_exp_line"], alpha=0.2,
                    label='Drive 10-90% Range')
    ax.plot(years, data['exp_mean'], color=PLOT_STYLE["color_exp_line"],
            marker='o', linewidth=2, markersize=4, label='Drive Average')

    ax.set_title(f"Fitness = {data['param_str']}", fontsize=COMBINED_LABELS["title_fontsize"],
                 fontweight='bold')
    ax.set_xticks(years[1::2])
    ax.tick_params(labelsize=COMBINED_LABELS["tick_labelsize"])
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 800)

for i in range(len(pipeline1_data), len(axes_flat)):
    axes_flat[i].set_visible(False)

fig_combined.text(COMBINED_LABELS["ylabel_x"], COMBINED_LABELS["ylabel_y"],
                  COMBINED_LABELS["ylabel_text"], ha='center', va='center',
                  rotation='vertical', fontsize=COMBINED_LABELS["ylabel_size"],
                  fontweight=COMBINED_LABELS["ylabel_weight"])
for row_i, col_i in [(2, 0), (1, 1), (1, 2)]:
    axes[row_i, col_i].set_xlabel(COMBINED_LABELS["xlabel_text"],
                                  fontsize=COMBINED_LABELS["xlabel_size"],
                                  fontweight=COMBINED_LABELS["xlabel_weight"],
                                  labelpad=18)

handles, labels = axes_flat[0].get_legend_handles_labels()
fig_combined.legend(handles, labels, loc='center',
                    bbox_to_anchor=(COMBINED_LABELS["legend_x"], COMBINED_LABELS["legend_y"]),
                    prop={'size': COMBINED_LABELS["legend_fontsize"],
                          'weight': COMBINED_LABELS["legend_weight"]},
                    ncol=COMBINED_LABELS["legend_ncol"], borderaxespad=0)

fig_combined.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.07,
                             wspace=COMBINED_LABELS["wspace"],
                             hspace=COMBINED_LABELS["hspace"])
output_filename = 'individual_plots_combined_331.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"\n✓ 3-3-1拼图已保存为: {output_filename}")
plt.close(fig_combined)

print("\n🔄 [Pipeline 2] 开始生成 2-Panel 全局综合动力学报表...")

data_dict_s2 = {}
for param_str, dfs in raw_exp_dfs.items():
    data_dict_s2[param_str] = []
    for df in dfs:
        df_selected = pd.DataFrame({
            'homo': df.iloc[:, 3],
            'hete': df.iloc[:, 4],
            'R1': df.iloc[:, 16],
            'Native_infection': df.iloc[:, 13]
        })
        data_dict_s2[param_str].append(df_selected)

final_data_s2 = {}
for param_str, dfs in data_dict_s2.items():
    final_data_s2[param_str] = pd.concat(dfs).groupby(level=0).mean()

sorted_params_s2 = sorted(data_dict_s2.keys(), key=lambda x: float(x))

SELECTED_PARAMS = []
for user_val in USER_INPUT_PARAMS:
    val_str = str(user_val)
    if val_str in sorted_params_s2:
        SELECTED_PARAMS.append(val_str)
    else:
        try:
            user_float = float(user_val)
            matched_key = next((k for k in sorted_params_s2 if np.isclose(float(k), user_float)), None)
            if matched_key:
                SELECTED_PARAMS.append(matched_key)
            else:
                print(f"  ⚠️ 警告: 实验数据中未检测到与对比参数 {user_val} 匹配的文件。")
        except ValueError:
            print(f"  ⚠️ 警告: 无法识别的参数格式 {user_val}。")

num_selected = len(SELECTED_PARAMS)

fig, (ax1, ax3, ax4) = plt.subplots(3, 1, figsize=PANEL3_STYLE["figsize"], dpi=300)
ax3.sharex(ax1)
colors = plt.cm.viridis(np.linspace(0.0, 1.0, len(sorted_params_s2)))

for i, param_str in enumerate(sorted_params_s2):
    df_avg = final_data_s2[param_str]
    time_steps = df_avg.index
    color = colors[i]

    carrier = (df_avg['homo'] + df_avg['hete']) / 100
    ax1.plot(time_steps, carrier, color=color, linestyle='-', linewidth=2)
    ax1.plot(time_steps, df_avg['R1'], color=color, linestyle='--', alpha=0.8)

    if param_str in SELECTED_PARAMS:
        annual_reps = []
        for df_rep in data_dict_s2[param_str]:
            if len(df_rep) >= 1055:
                weekly_vals = df_rep['Native_infection'].iloc[15:1055].values
                annual_reps.append(weekly_vals.reshape(20, 52).sum(axis=1))
        annual_reps = np.array(annual_reps)

        if annual_reps.size > 0:
            annual_mean = np.mean(annual_reps, axis=0)
            annual_sem = np.std(annual_reps, axis=0, ddof=1) / np.sqrt(len(annual_reps))
        else:
            annual_mean = np.zeros(20)
            annual_sem = np.zeros(20)

        current_selected_idx = SELECTED_PARAMS.index(param_str)
        year_centers = 16 + np.arange(20) * 52 + 26
        bar_width = 38.0 / max(num_selected, 1)
        pos = year_centers + (current_selected_idx - (num_selected - 1) / 2) * bar_width

        normalized_mean = annual_mean / baseline_annual_mean_s2
        normalized_sem = annual_sem / baseline_annual_mean_s2

        ax3.bar(pos, normalized_mean, width=bar_width, yerr=normalized_sem,
                color=color, linewidth=0.3, edgecolor='black', label=f'{param_str}',
                error_kw={'ecolor': 'gray', 'capsize': 1.5, 'linewidth': 0.8, 'alpha': 0.8})

        print(f"\n📈 [数据校验对照表] 参数 DD = {param_str} 的归一化对齐结果：")
        print(
            f"{'年份(Year)':<12}{'基准组年均值(Baseline)':<24}{'实验组年均值(Exp)':<22}{'归一化比值(Fold Change)':<24}")
        print("-" * 80)
        for yr in range(20):
            print(
                f"Year {yr + 1:<8}{baseline_annual_mean_s2[yr]:<24.2f}{annual_mean[yr]:<22.2f}{normalized_mean[yr]:<24.4f}")
        print("-" * 80)


year_centers = 16 + np.arange(20) * 52 + 26
ax3.set_xticks(year_centers)
ax3.set_xticklabels([f"{y}" for y in range(1, 21)])

for boundary in np.arange(16, 1056 + 52, 52):
    for ax in [ax1, ax3]:
        ax.axvline(boundary, color='lightgray', linestyle='--', linewidth=1, alpha=0.6, zorder=0)

ax1.set_title('Cargo Carrier and R1 Frequency',
              fontsize=PANEL3_STYLE["title_fontsize"], fontweight='bold',
              pad=PANEL3_STYLE["title_pad"])
ax1.set_ylabel('Frequency', fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=18)
ax1.set_xlabel('Year', fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=12)
ax1.set_ylim(-0.05, 1.05)
ax1.set_xlim(16, 1055)
ax1.grid(True, axis='y', linestyle=':', alpha=0.6)

ax3.set_title('New Infections', fontsize=PANEL3_STYLE["title_fontsize"],
              fontweight='bold', pad=PANEL3_STYLE["title_pad"])
ax3.set_xlim(16, 1055)
ax3.set_xlabel('Year', fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=12)
ax3.set_ylabel('New Infections Fold Change', fontsize=PANEL3_STYLE["label_fontsize"],
               fontweight='bold', labelpad=18)
ax3.grid(True, axis='y', linestyle=':', alpha=0.6)
ax3.axhline(1.0, color=PLOT_STYLE["color_base_bar"], linestyle='-.', linewidth=1.2, alpha=0.7)

ax1.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"], labelbottom=True)
ax3.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"])


print(f"\n🔄 [Pipeline 3] 各参数首次超过 Baseline 后 {BURDEN_WINDOW_YEARS} 年感染总量归一化分析...")

six_year_results = {}
all_raw_ratios = []

for param_str in sorted_params_s2:
    annual_reps_all = []
    for df_rep in data_dict_s2[param_str]:
        if len(df_rep) >= 1055:
            weekly_vals = df_rep['Native_infection'].iloc[15:1055].values
            annual_reps_all.append(weekly_vals.reshape(20, 52).sum(axis=1))
    annual_reps_all = np.array(annual_reps_all)

    if annual_reps_all.size > 0:
        annual_mean_all = np.mean(annual_reps_all, axis=0)
    else:
        annual_mean_all = np.zeros(20)

    exceed_mask = annual_mean_all > baseline_annual_mean_s2
    if np.any(exceed_mask):
        start_yr = np.argmax(exceed_mask)
        end_yr = min(start_yr + BURDEN_WINDOW_YEARS, 20)
        n_actual_yrs = end_yr - start_yr

        exp_total_6yr = np.sum(annual_mean_all[start_yr:end_yr])
        base_total_6yr = np.sum(baseline_annual_mean_s2[start_yr:end_yr])
        ratio = exp_total_6yr / base_total_6yr if base_total_6yr > 0 else np.nan

        per_rep_ratios = []
        for rep_annual in annual_reps_all:
            rep_exp_sum = np.sum(rep_annual[start_yr:end_yr])
            rep_ratio = rep_exp_sum / base_total_6yr if base_total_6yr > 0 else np.nan
            per_rep_ratios.append(rep_ratio)
        all_raw_ratios.append((param_str, per_rep_ratios))

        valid_rep_ratios = np.array([r for r in per_rep_ratios if not np.isnan(r)])
        if len(valid_rep_ratios) >= 2 and np.std(valid_rep_ratios, ddof=1) > 0:
            t_stat, p_val = stats.ttest_1samp(valid_rep_ratios, popmean=PVALUE_TEST_POPMEAN)
        else:
            t_stat, p_val = np.nan, np.nan

        six_year_results[param_str] = {
            'start_year': start_yr + 1,
            'years_used': n_actual_yrs,
            'exp_sum': exp_total_6yr,
            'base_sum': base_total_6yr,
            'ratio': ratio,
            'sem': np.std(per_rep_ratios, ddof=1) / np.sqrt(len(per_rep_ratios)),
            'n_reps': len(valid_rep_ratios),
            't_stat': t_stat,
            'p_value': p_val,
        }
    else:
        six_year_results[param_str] = None
        per_rep_ratios = []
        for rep_annual in annual_reps_all:
            per_rep_ratios.append(np.nan)
        all_raw_ratios.append((param_str, per_rep_ratios))

header = (f"{'Parameter':<12} {'Start Yr':<10} {'#Yrs':<8} {f'Exp {BURDEN_WINDOW_YEARS}yr Sum':<16} "
          f"{f'Base {BURDEN_WINDOW_YEARS}yr Sum':<16} {'Ratio':<10} {'SEM':<10} {'p-value':<12} {'Sig':<6}")
print(f"\n{header}")
print("-" * len(header))
for param_str in sorted_params_s2:
    r = six_year_results[param_str]
    if r:
        print(f"{param_str:<12} {r['start_year']:<10} {r['years_used']:<8} "
              f"{r['exp_sum']:<16.2f} {r['base_sum']:<16.2f} {r['ratio']:<10.4f} {r['sem']:<10.4f} "
              f"{r['p_value']:<12.4g} {p_to_stars(r['p_value']):<6}")
    else:
        print(f"{param_str:<12} {'—':<10} {'—':<8} {'—':<16} {'—':<16} {'—':<10} {'—':<10} {'—':<12} {'—':<6}")

excel_rows = []
excel_rep_rows = []
for p_str in [p for p in sorted_params_s2 if six_year_results[p] is not None]:
    r = six_year_results[p_str]
    excel_rows.append({
        'Parameter (Fitness)': p_str,
        'Start Year': r['start_year'],
        'Years Used': r['years_used'],
        f'Exp {BURDEN_WINDOW_YEARS}yr Sum': r['exp_sum'],
        f'Base {BURDEN_WINDOW_YEARS}yr Sum': r['base_sum'],
        'Mean Fold Change': r['ratio'],
        'SEM': r['sem'],
        'n (replicates)': r['n_reps'],
        't statistic (one-sample t-test vs 1.0)': r['t_stat'],
        'p-value (one-sample t-test vs 1.0)': r['p_value'],
        'Significance': p_to_stars(r['p_value']),
    })
    for rep_i, v in enumerate(dict(all_raw_ratios)[p_str]):
        excel_rep_rows.append({'Parameter (Fitness)': p_str, 'Replicate': rep_i + 1, 'Fold Change': v})

with pd.ExcelWriter(PVALUE_EXCEL_NAME, engine='openpyxl') as writer:
    pd.DataFrame(excel_rows).to_excel(writer, sheet_name='p-values', index=False)
    pd.DataFrame(excel_rep_rows).to_excel(writer, sheet_name='per-replicate fold change', index=False)
print(f"\n✓ p 值结果已导出 Excel: {PVALUE_EXCEL_NAME}（星号惯例: ns p≥0.05, * p<0.05, ** p<0.01, *** p<0.001）")

valid_params = [p for p in sorted_params_s2 if six_year_results[p] is not None]
if valid_params:
    x_pos = np.arange(len(valid_params))
    means = [six_year_results[p]['ratio'] for p in valid_params]
    sems = [six_year_results[p]['sem'] for p in valid_params]
    raw_data = [dict(all_raw_ratios)[p] for p in valid_params]

    ax4.errorbar(x_pos, means, yerr=sems, fmt='none',
                 color=PLOT_STYLE["color_summary_mean"], ecolor=PLOT_STYLE["color_summary_mean"],
                 capsize=6, linewidth=2, zorder=4)

    ax4.hlines(means, x_pos - 0.15, x_pos + 0.15,
               colors=PLOT_STYLE["color_summary_mean"], linewidths=3.5, zorder=5,
               label='Experimental Average')

    for i, ratios in enumerate(raw_data):
        valid_ratios = [v for v in ratios if not np.isnan(v)]
        if valid_ratios:
            x_jitter = np.random.uniform(i - 0.18, i + 0.18, size=len(valid_ratios))
            ax4.scatter(x_jitter, valid_ratios, color=PLOT_STYLE["color_exp_scatter"], alpha=0.4, s=20, zorder=3)

    ax4.axhline(1.0, color=PLOT_STYLE["color_base_bar"], linestyle='--', linewidth=1.5, zorder=1,
                label='Normalized Baseline')

    p_vals = [six_year_results[p]['p_value'] for p in valid_params]
    for i, (m, pv) in enumerate(zip(means, p_vals)):
        ax4.text(i, 0.90,
                 f'{m:.2f}x',
                 transform=ax4.get_xaxis_transform(),
                 ha='center', va='top',
                 color=PLOT_STYLE["color_summary_mean"],
                 fontsize=PANEL3_STYLE["annot_fontsize"], fontweight='bold', zorder=5)
        star = p_to_stars(pv)
        if star:
            ax4.text(i, 0.97,
                     star,
                     transform=ax4.get_xaxis_transform(),
                     ha='center', va='top',
                     color='black', fontsize=PANEL3_STYLE["star_fontsize"], fontweight='bold', zorder=5)

    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'{p}' for p in valid_params])
    ax4.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"])
    ax4.set_ylabel('New Infections Fold Change',
                   fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=18)
    ax4.set_xlabel('Drive Homozygote Fitness', fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=12)
    ax4.set_ylim(0.5, 2.3)
    ax4.set_xlim(-0.5, len(valid_params) - 0.5)
    ax4.set_title('Total New Infections After Drive Failure (6 years)',
                  fontsize=PANEL3_STYLE["title_fontsize"], fontweight='bold',
                  pad=PANEL3_STYLE["title_pad"])
    ax4.grid(axis='y', alpha=0.3)

    FS = PANEL3_STYLE["legend_fontsize"]
    fig_w_in, fig_h_in = fig.get_size_inches()
    legend_strings = (['Cargo Carrier frequency', 'R1 allele frequency',
                       'Drive Homozygote Fitness:', 'Experimental Average',
                       'Normalized Baseline']
                      + [f'{p}' for p in sorted_params_s2])
    probe = [fig.text(0.5, 0.5, s, fontsize=FS) for s in legend_strings]
    fig.canvas.draw()
    w_max = max(t.get_window_extent().width for t in probe) / (fig_w_in * fig.dpi)
    for t in probe:
        t.remove()
    reserve = 0.03 + w_max + 0.022

    plt.tight_layout(rect=[0, 0, 1 - reserve, 1])
    fig.subplots_adjust(hspace=PANEL3_STYLE["hspace"])
    fig.align_ylabels([ax1, ax3, ax4])

    ROW = 1.3 * FS / (72.0 * fig_h_in)
    SEG = 2.2 * FS / (72.0 * fig_w_in)
    GAP = 0.5 * FS / (72.0 * fig_w_in)
    PAD_X = 8 / (72.0 * fig_w_in)
    PAD_Y = 6 / (72.0 * fig_h_in)

    blocks = []

    def new_block():
        blocks.append([])

    def leg_line(x0, y, color, linestyle='-', lw=2.5):
        ln = Line2D([x0, x0 + SEG], [y, y], color=color,
                    linestyle=linestyle, linewidth=lw,
                    transform=fig.transFigure, clip_on=False)
        fig.add_artist(ln)
        blocks[-1].append(ln)

    def leg_text(x, y, s):
        blocks[-1].append(fig.text(x, y, s, fontsize=FS, ha='left', va='center'))

    def leg_x(ax):
        p = ax.get_position()
        return p.x1 + PANEL3_STYLE["legend_gap"] * p.width

    new_block()
    x_r = leg_x(ax1)
    y = ax1.get_position().y1 - 0.6 * ROW
    leg_text(x_r, y, 'Cargo Carrier frequency')
    y -= ROW
    leg_line(x_r, y, 'black')
    y -= ROW
    leg_text(x_r, y, 'R1 allele frequency')
    y -= ROW
    leg_line(x_r, y, 'black', linestyle='--')
    y -= 1.3 * ROW
    leg_text(x_r, y, 'Drive Homozygote Fitness:')
    for idx, p_str in enumerate(sorted_params_s2):
        y -= ROW
        leg_line(x_r, y, colors[idx], lw=3)
        leg_text(x_r + SEG + GAP, y, p_str)

    new_block()
    x_r = leg_x(ax3)
    y = ax3.get_position().y1 - 0.6 * ROW
    leg_text(x_r, y, 'Drive Homozygote Fitness:')
    for p_str in SELECTED_PARAMS:
        idx = sorted_params_s2.index(p_str)
        y -= ROW
        leg_line(x_r, y, colors[idx], lw=3)
        leg_text(x_r + SEG + GAP, y, p_str)

    new_block()
    x_r = leg_x(ax4)
    y = ax4.get_position().y1 - 0.6 * ROW
    leg_line(x_r, y, PLOT_STYLE["color_summary_mean"], lw=3.5)
    leg_text(x_r + SEG + GAP, y, 'Experimental Average')
    y -= ROW
    leg_line(x_r, y, PLOT_STYLE["color_base_bar"], linestyle='--')
    leg_text(x_r + SEG + GAP, y, 'Normalized Baseline')

    fig.canvas.draw()
    inv = fig.transFigure.inverted()
    for artists in blocks:
        x0, y0, x1, y1 = 1.0, 1.0, 0.0, 0.0
        for a in artists:
            bb = a.get_window_extent()
            bx0, by0 = inv.transform((bb.x0, bb.y0))
            bx1, by1 = inv.transform((bb.x1, bb.y1))
            x0, y0 = min(x0, bx0), min(y0, by0)
            x1, y1 = max(x1, bx1), max(y1, by1)
        fig.add_artist(Rectangle((x0 - PAD_X, y0 - PAD_Y),
                                 (x1 - x0) + 2 * PAD_X, (y1 - y0) + 2 * PAD_Y,
                                 facecolor='white', edgecolor='black', linewidth=0.8,
                                 transform=fig.transFigure, zorder=0.5))

    combined_filename = 'simulation_results_plot_3panels.png'
    plt.savefig(combined_filename, dpi=300, bbox_inches='tight')
    print(f"\n✓ ✨ 3-Panel 大图表已保存为: {combined_filename}")
    plt.close(fig)

print("\n✅ 所有图表生成完成！")
