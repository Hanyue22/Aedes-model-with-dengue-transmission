import os
import re
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy import stats

# =============================================================
# ⚙️ 全局配置区域
# =============================================================
BURN_IN_WEEKS = 15
WEEKS_PER_YEAR = 52
BURDEN_WINDOW_YEARS = 6  # 🔧 一键修改：首次超baseline后累计统计的年数

# 显著性检验配置
PVALUE_EXCEL_NAME = 'p_values_total_infections_6yr.xlsx'  # p 值导出的 Excel 文件名
PVALUE_TEST_POPMEAN = 1.0  # 单样本 t 检验的对照值（Normalized Baseline = 1）

# 1. 路径与模式配置
BASELINE_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_FILE_PATTERN = "mod_hs_dd_*.xlsx"
USER_INPUT_PARAMS = [0.75, 0.825, 0.9]  # 三面板大图中你想对比展示的参数

# 2. 统一列索引定义 (0-based)
COL_FERTILE_FEMALE = 2  # 第 3 列
COL_NEW_INFECTION = 6  # 第 7 列
COL_POP_IMMUNITY = 11  # 第 12 列
COL_INTRO_CASE = 12  # 第 13 列
COL_EXP_NATIVE = 13  # 第 14 列 (实验组 native infection 直接使用该列)

COL_FREQS = {
    'wt': 14,  # 第 15 列
    'dr': 15,  # 第 16 列
    'r1': 16,  # 第 17 列
    'r2': 17,  # 第 18 列
}

# 绘图样式配置 (参考 Visualize.py)
PLOT_STYLE = {
    "color_base_line": 'gray',          # Baseline 折线/填充
    "color_exp_line": 'red',            # Drive 折线/填充
    "color_exp_scatter": 'navy',        # 散点颜色
    "color_summary_mean": 'crimson',    # 均值短横线 + 误差棒
    "color_base_bar": 'black',          # Normalized Baseline 虚线
    "dpi": 300,
}

# =============================================================
# 🏷️ 3-3-1 拼图 (individual_plots_combined_331) 标签 / 图例配置
# -------------------------------------------------------------
# 坐标均为图形比例 (figure fraction)：x∈[0,1] 左→右，y∈[0,1] 下→上
# 调整这几个数值即可控制共享 X/Y 轴标签与图例的位置与字号
# =============================================================
COMBINED_LABELS = {
    # —— 共享 Y 轴标签（左侧，垂直居中）——
    "ylabel_text":   'Annual new cases',
    "ylabel_x":      0.0,       # 横向位置（图比例）；用正值避免画布左侧外扩留白
    "ylabel_y":      0.5,        # 0.5 = 垂直居中
    "ylabel_size":   32,
    "ylabel_weight": 'bold',     # 🔧 加粗

    # —— 共享 X 轴标签（底部，水平居中）——
    "xlabel_text":   'Year',
    "xlabel_x":      0.5,        # 0.5 = 水平居中
    "xlabel_y":      -0.02,      # 越小越靠下
    "xlabel_size":   32,
    "xlabel_weight": 'bold',     # 🔧 加粗

    # —— 共享图例（2×2，放进第三排右侧空白格）——
    "legend_fontsize": 26,
    "legend_weight":   'bold',   # 🔧 加粗
    "legend_ncol":     2,                 # 每行图例项数（2 列 × 2 行）
    "legend_x":        0.69,               # 第三排空白区域（第 2/3 列）的水平中心
    "legend_y":        0.19,              # 第三排空白区域的垂直中心

    # —— 整图尺寸 / 子图间距 / 刻度 ——
    "figsize":        (22, 20),  # 🔧 整图尺寸 (宽, 高)；放大整图 → 子图不缩小同时空隙更大
    "wspace":         0.2,      # 🔧 列间距（左右子图空隙），越大越宽
    "hspace":         0.45,      # 🔧 行间距（上下子图空隙），越大越宽
    "tick_labelsize": 20,        # 🔧 子图刻度数字字号
    "title_fontsize": 32,        # 🔧 子图标题 (Fitness = x) 字号
}

# =============================================================
# 🏷️ 3-Panel 大图 (simulation_results_plot_3panels) 字号配置
# =============================================================
PANEL3_STYLE = {
    "title_fontsize": 22,    # 各 Panel 标题
    "label_fontsize": 20,    # X/Y 轴标签
    "tick_fontsize": 20,     # 刻度数字
    "legend_fontsize": 19,   # 右侧图例
    "annot_fontsize": 17,    # fold change 数值标注
    "star_fontsize": 19,     # 显著性星号
    "figsize": (14, 18),     # 3-Panel 画布（加高：容纳标题间距/更大行距/完整图例）
    "title_pad": 16,         # Panel 标题与绘图区的间距
    "hspace": 0.4,          # 三个子图之间的行距
    "legend_gap": 0.045,     # 图例块与子图右边缘的间距（axes 宽度比例）
}



# =============================================================
# 🛠️ 公共辅助工具函数
# =============================================================
def annual_sum(series):
    """脚本 1 的专属年求和机制（动态计算总年数）"""
    usable = series.iloc[BURN_IN_WEEKS:]
    n_years = len(usable) // WEEKS_PER_YEAR
    return np.array([
        usable.iloc[i * WEEKS_PER_YEAR:(i + 1) * WEEKS_PER_YEAR].sum()
        for i in range(n_years)
    ])


def compute_annual_replicates(dfs, col_idx):
    """计算所有重复实验的年度数据"""
    all_reps_annual = []
    for df in dfs:
        weekly_vals = df.iloc[:, col_idx].iloc[BURN_IN_WEEKS:BURN_IN_WEEKS + 20 * WEEKS_PER_YEAR].values
        reshaped = weekly_vals[:20 * WEEKS_PER_YEAR].reshape(20, WEEKS_PER_YEAR)
        all_reps_annual.append(reshaped.sum(axis=1))
    return np.array(all_reps_annual)


def process_annual_cases_reps(reps_array):
    """处理重复实验数据，返回均值、10-90%范围"""
    mean_v = np.mean(reps_array, axis=0)
    low_v = np.percentile(reps_array, 10, axis=0)
    high_v = np.percentile(reps_array, 90, axis=0)
    return mean_v, low_v, high_v


def p_to_stars(p):
    """按惯例把 p 值转为显著性星号（ns / * / ** / ***，最多三颗）"""
    if p is None or np.isnan(p):
        return ''
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


# =============================================================
# 📊 1. 数据加载与预处理（只读一次磁盘，多方复用）
# =============================================================
print("📂 正在读取基准组 (Baseline) 数据...")
base_files = [
    f for f in glob.glob(os.path.join(BASELINE_DIR, '*.xlsx'))
    if not os.path.basename(f).startswith('~$')
]
if not base_files:
    raise FileNotFoundError(f"在路径 {BASELINE_DIR} 下没有找到有效的 .xlsx 基准数据文件！")

# 预先载入所有 Baseline DataFrames
raw_base_dfs = [pd.read_excel(f, header=0) for f in base_files]

# --- [计算流 1] 严格保留原脚本 1 的 Baseline 处理逻辑 ---
stacked_base = np.stack([df.values for df in raw_base_dfs], axis=0)
mean_base_vals = stacked_base.mean(axis=0)
baseline_s1 = pd.DataFrame(mean_base_vals, columns=raw_base_dfs[0].columns)
baseline_native_weekly_s1 = baseline_s1.iloc[:, COL_NEW_INFECTION] - baseline_s1.iloc[:, COL_INTRO_CASE]
baseline_native_annual_s1 = annual_sum(baseline_native_weekly_s1)

# 计算baseline的10-90%范围用于Pipeline 1的绘图
baseline_reps_s1 = compute_annual_replicates(raw_base_dfs, COL_NEW_INFECTION)
# 从baseline reps中减去intro case得到native infection reps
baseline_intro_reps = []
for df in raw_base_dfs:
    intro_weekly = df.iloc[:, COL_INTRO_CASE].iloc[BURN_IN_WEEKS:BURN_IN_WEEKS + 20 * WEEKS_PER_YEAR].values
    intro_reshaped = intro_weekly[:20 * WEEKS_PER_YEAR].reshape(20, WEEKS_PER_YEAR)
    baseline_intro_reps.append(intro_reshaped.sum(axis=1))
baseline_intro_reps = np.array(baseline_intro_reps)
baseline_native_reps_s1 = baseline_reps_s1 - baseline_intro_reps
baseline_mean_s1, baseline_low_s1, baseline_high_s1 = process_annual_cases_reps(baseline_native_reps_s1)

# --- [计算流 2] 严格保留原脚本 2 的 Baseline 处理逻辑 ---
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

# 将实验文件按参数分组
exp_groups = {}
for f in exp_files:
    m = re.match(r'mod_hs_dd_(\d+\.?\d*)', os.path.basename(f))
    if m:
        param_str = m.group(1)
        exp_groups.setdefault(param_str, []).append(f)

# 一次性将所有实验组的 Excel 文件读入内存，防止重复 I/O
raw_exp_dfs = {}
for param_str, files in exp_groups.items():
    raw_exp_dfs[param_str] = [pd.read_excel(f, header=0) for f in files]
print(f"✓ 成功加载 {len(exp_groups)} 组实验数据文件。")

# =============================================================
# 📈 2. 执行原脚本 1 的逻辑：独立曲线绘制与定量分析
# =============================================================
print("\n🔄 [Pipeline 1] 开始生成各参数独立趋势图及定量分析...")

# 存储所有参数的数据用于拼图
pipeline1_data = []

for param_str, dfs in sorted(exp_groups.items(), key=lambda x: float(x[0])):
    dd = float(param_str)

    # 使用已经预载好的内存数据，重现脚本 1 的 load_and_average
    dfs_s1 = raw_exp_dfs[param_str]
    stacked_exp = np.stack([df.values for df in dfs_s1], axis=0)
    mean_exp_vals = stacked_exp.mean(axis=0)
    exp_s1 = pd.DataFrame(mean_exp_vals, columns=dfs_s1[0].columns)

    # 提取时间序列并求年和
    native_weekly_s1 = exp_s1.iloc[:, COL_EXP_NATIVE]
    native_annual_s1 = annual_sum(native_weekly_s1)
    years_s1 = np.arange(1, len(native_annual_s1) + 1)

    # 计算实验组的10-90%范围
    exp_reps_s1 = compute_annual_replicates(dfs_s1, COL_EXP_NATIVE)
    exp_mean_s1, exp_low_s1, exp_high_s1 = process_annual_cases_reps(exp_reps_s1)

    # 保存数据用于拼图
    pipeline1_data.append({
        'param_str': param_str,
        'years': years_s1,
        'exp_mean': exp_mean_s1,
        'exp_low': exp_low_s1,
        'exp_high': exp_high_s1,
        'native_annual': native_annual_s1
    })

    # 绘图逻辑：参考 Visualize.py 的 fill_between 风格
    fig, ax = plt.subplots(1, 1, figsize=(10, 7), dpi=300, facecolor='w', edgecolor='k')

    # Baseline: fill_between + 折线
    ax.fill_between(years_s1, baseline_low_s1, baseline_high_s1,
                    color=PLOT_STYLE["color_base_line"], alpha=0.15,
                    label='Baseline 10-90% Range')
    ax.plot(years_s1, baseline_mean_s1, color=PLOT_STYLE["color_base_line"],
            linestyle='--', marker='x', label='Baseline Average')

    # Experimental: fill_between + 折线
    ax.fill_between(years_s1, exp_low_s1, exp_high_s1,
                    color=PLOT_STYLE["color_exp_line"], alpha=0.2,
                    label='Drive 10-90% Range')
    ax.plot(years_s1, exp_mean_s1, color=PLOT_STYLE["color_exp_line"],
            marker='o', linewidth=2, label='Drive Average')

    ax.set_ylabel('Annual new cases', fontsize=14)
    ax.set_xticks(years_s1)
    ax.tick_params(axis='both', labelsize=COMBINED_LABELS["tick_labelsize"])   # 刻度数字字号
    ax.set_xlabel('Year', fontsize=14)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.title("Fitness = " + param_str, fontsize=20)
    plt.tight_layout()
    plt.savefig(f"{param_str}.png", dpi=300)
    plt.close(fig)

    # 定量结果输出保持原样
    delta = native_annual_s1 - baseline_native_annual_s1
    affected = np.where((delta > 0))[0]
    if len(affected) > 0:
        start = years_s1[affected[0]]
        end = years_s1[affected[-1]]
        peak = delta[affected].max()
        print(f"  - Fitness = {param_str}: native cases increase from year {start} to {end}, peak +{peak:.2f}")
    else:
        print(f"  - DD {param_str}: no native case increase relative to baseline")

# =============================================================
# 📊 Pipeline 1.5: 生成3-3-1拼图
# =============================================================
print("\n🔄 [Pipeline 1.5] 生成3-3-1拼图...")

# 创建3x3的子图布局
nrows, ncols = 3, 3
fig_combined, axes = plt.subplots(nrows, ncols, figsize=COMBINED_LABELS["figsize"], dpi=300)
axes_flat = axes.flatten()

# 为每个参数绘制子图
for i, data in enumerate(pipeline1_data):
    ax = axes_flat[i]
    years = data['years']

    # Baseline: fill_between + 折线
    ax.fill_between(years, baseline_low_s1, baseline_high_s1,
                    color=PLOT_STYLE["color_base_line"], alpha=0.15,
                    label='Baseline 10-90% Range')
    ax.plot(years, baseline_mean_s1, color=PLOT_STYLE["color_base_line"],
            linestyle='--', marker='x', markersize=4, label='Baseline Average')

    # Experimental: fill_between + 折线
    ax.fill_between(years, data['exp_low'], data['exp_high'],
                    color=PLOT_STYLE["color_exp_line"], alpha=0.2,
                    label='Drive 10-90% Range')
    ax.plot(years, data['exp_mean'], color=PLOT_STYLE["color_exp_line"],
            marker='o', linewidth=2, markersize=4, label='Drive Average')

    # 设置子图属性
    ax.set_title(f"Fitness = {data['param_str']}", fontsize=COMBINED_LABELS["title_fontsize"],
                 fontweight='bold')
    ax.set_xticks(years[1::2])  # 隔年显示刻度
    ax.tick_params(labelsize=COMBINED_LABELS["tick_labelsize"])
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 800)  # 固定ylim到800

# 隐藏未使用的子图 (3+3+1=7个，共9个位置，隐藏最后2个)
for i in range(len(pipeline1_data), len(axes_flat)):
    axes_flat[i].set_visible(False)

# 居中的共享 X / Y 轴标签（各仅一个，整体居中）—— 位置/字号见顶部 COMBINED_LABELS
fig_combined.text(COMBINED_LABELS["ylabel_x"], COMBINED_LABELS["ylabel_y"],
                  COMBINED_LABELS["ylabel_text"], ha='center', va='center',
                  rotation='vertical', fontsize=COMBINED_LABELS["ylabel_size"],
                  fontweight=COMBINED_LABELS["ylabel_weight"])
# 3 个 X label，用 set_xlabel 分别放在各列最底部可见子图的 X 轴下方
# 第1列 → row 2 (第3行), 第2/3列 → row 1 (第2行，因为 row 2 被隐藏)
for row_i, col_i in [(2, 0), (1, 1), (1, 2)]:
    axes[row_i, col_i].set_xlabel(COMBINED_LABELS["xlabel_text"],
                                  fontsize=COMBINED_LABELS["xlabel_size"],
                                  fontweight=COMBINED_LABELS["xlabel_weight"],
                                  labelpad=18)

# 添加共享的图例 (从第一个子图获取handles) —— 2×2 放进第三排右侧空白格，位置/字号见顶部 COMBINED_LABELS
handles, labels = axes_flat[0].get_legend_handles_labels()
fig_combined.legend(handles, labels, loc='center',
                    bbox_to_anchor=(COMBINED_LABELS["legend_x"], COMBINED_LABELS["legend_y"]),
                    prop={'size': COMBINED_LABELS["legend_fontsize"],
                          'weight': COMBINED_LABELS["legend_weight"]},
                    ncol=COMBINED_LABELS["legend_ncol"], borderaxespad=0)

# 子图间距 —— 间距/刻度见顶部 COMBINED_LABELS
fig_combined.subplots_adjust(left=0.06, right=0.99, top=0.95, bottom=0.07,
                             wspace=COMBINED_LABELS["wspace"],
                             hspace=COMBINED_LABELS["hspace"])
output_filename = 'individual_plots_combined_331.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"\n✓ 3-3-1拼图已保存为: {output_filename}")
plt.close(fig_combined)

# =============================================================
# 🎨 3. 执行原脚本 2 的逻辑：两面板大图合并绘制 (去掉了Panel 2)
# =============================================================
print("\n🔄 [Pipeline 2] 开始生成 2-Panel 全局综合动力学报表...")

# 严格对齐原脚本 2 数据转换映射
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

# 匹配目标展示参数机制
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

# 3-panel 画布：三张子图等高；ax1/ax3 都带 xlabel 后用统一 hspace 即可让上下空隙对齐
fig, (ax1, ax3, ax4) = plt.subplots(3, 1, figsize=PANEL3_STYLE["figsize"], dpi=300)
ax3.sharex(ax1)   # 仅 ax1/ax3 共享 x；ax4 独立（DD 参数轴）
colors = plt.cm.viridis(np.linspace(0.0, 1.0, len(sorted_params_s2)))

for i, param_str in enumerate(sorted_params_s2):
    df_avg = final_data_s2[param_str]
    time_steps = df_avg.index
    color = colors[i]

    # Panel 1: 载体与抗性频率
    carrier = (df_avg['homo'] + df_avg['hete']) / 100
    ax1.plot(time_steps, carrier, color=color, linestyle='-', linewidth=2)
    ax1.plot(time_steps, df_avg['R1'], color=color, linestyle='--', alpha=0.8)

    # 处理特定的柱状对比图参数
    if param_str in SELECTED_PARAMS:
        annual_reps = []
        for df_rep in data_dict_s2[param_str]:
            if len(df_rep) >= 1055:
                weekly_vals = df_rep['Native_infection'].iloc[15:1055].values
                annual_reps.append(weekly_vals.reshape(20, 52).sum(axis=1))
        annual_reps = np.array(annual_reps)

        if annual_reps.size > 0:
            annual_mean = np.mean(annual_reps, axis=0)
            # 【修改】：使用 SEM 而不是 STD
            annual_sem = np.std(annual_reps, axis=0, ddof=1) / np.sqrt(len(annual_reps))
        else:
            annual_mean = np.zeros(20)
            annual_sem = np.zeros(20)

        current_selected_idx = SELECTED_PARAMS.index(param_str)
        year_centers = 16 + np.arange(20) * 52 + 26
        bar_width = 38.0 / max(num_selected, 1)
        pos = year_centers + (current_selected_idx - (num_selected - 1) / 2) * bar_width

        # 【修改】直接画归一化柱状图 (原Panel 3的内容，现在成为唯一的柱状图Panel)
        normalized_mean = annual_mean / baseline_annual_mean_s2
        normalized_sem = annual_sem / baseline_annual_mean_s2

        ax3.bar(pos, normalized_mean, width=bar_width, yerr=normalized_sem,
                color=color, linewidth=0.3, edgecolor='black', label=f'{param_str}',
                error_kw={'ecolor': 'gray', 'capsize': 1.5, 'linewidth': 0.8, 'alpha': 0.8})

        # 控制台数据对齐打印
        print(f"\n📈 [数据校验对照表] 参数 DD = {param_str} 的归一化对齐结果：")
        print(
            f"{'年份(Year)':<12}{'基准组年均值(Baseline)':<24}{'实验组年均值(Exp)':<22}{'归一化比值(Fold Change)':<24}")
        print("-" * 80)
        for yr in range(20):
            print(
                f"Year {yr + 1:<8}{baseline_annual_mean_s2[yr]:<24.2f}{annual_mean[yr]:<22.2f}{normalized_mean[yr]:<24.4f}")
        print("-" * 80)

# 🚀 右侧图例改为"自绘图例块"（见 savefig 前的统一绘制代码）：
# frequency 文字在上、线段标志在文字下方；fitness 标志左端与 "Drive" 开头对齐，
# 整块宽度由文字列决定（不再叠加左侧标志列），从而压缩图例宽度

# X轴刻度设置
year_centers = 16 + np.arange(20) * 52 + 26
ax3.set_xticks(year_centers)
ax3.set_xticklabels([f"{y}" for y in range(1, 21)])

# 统一绘制每年分界线
for boundary in np.arange(16, 1056 + 52, 52):
    for ax in [ax1, ax3]:
        ax.axvline(boundary, color='lightgray', linestyle='--', linewidth=1, alpha=0.6, zorder=0)

# 子图样式微调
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

# 刻度：图1也显示 x 刻度标签（sharex 默认隐藏上方子图的 x 标签）+ 放大刻度字号
ax1.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"], labelbottom=True)
ax3.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"])

# 注：ax4（6 年反弹散点）在下方 Pipeline 3 绘制；整图统一布局与保存在那里完成

# =============================================================
# 📊 4. 新增模块：首次超过 Baseline 后 N 年感染累计归一化（散点+均值+SEM误差棒）
# =============================================================
print(f"\n🔄 [Pipeline 3] 各参数首次超过 Baseline 后 {BURDEN_WINDOW_YEARS} 年感染总量归一化分析...")

six_year_results = {}
all_raw_ratios = []  # (param_str, per_replicate_ratio_list) 供散点图使用

for param_str in sorted_params_s2:
    # 对每个参数计算年均值（对所有重复实验取平均）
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

    # 找到实验均值首次超过 Baseline 对应年份的起点
    exceed_mask = annual_mean_all > baseline_annual_mean_s2
    if np.any(exceed_mask):
        start_yr = np.argmax(exceed_mask)  # 第一个 True 的索引
        end_yr = min(start_yr + BURDEN_WINDOW_YEARS, 20)
        n_actual_yrs = end_yr - start_yr

        exp_total_6yr = np.sum(annual_mean_all[start_yr:end_yr])
        base_total_6yr = np.sum(baseline_annual_mean_s2[start_yr:end_yr])
        ratio = exp_total_6yr / base_total_6yr if base_total_6yr > 0 else np.nan

        # 逐重复实验计算 per-replicate ratio（使用同一个 start_yr）
        per_rep_ratios = []
        for rep_annual in annual_reps_all:
            rep_exp_sum = np.sum(rep_annual[start_yr:end_yr])
            rep_ratio = rep_exp_sum / base_total_6yr if base_total_6yr > 0 else np.nan
            per_rep_ratios.append(rep_ratio)
        all_raw_ratios.append((param_str, per_rep_ratios))

        # 显著性检验：单样本 t 检验（每重复 fold change vs Normalized Baseline = 1）
        valid_rep_ratios = np.array([r for r in per_rep_ratios if not np.isnan(r)])
        if len(valid_rep_ratios) >= 2 and np.std(valid_rep_ratios, ddof=1) > 0:
            t_stat, p_val = stats.ttest_1samp(valid_rep_ratios, popmean=PVALUE_TEST_POPMEAN)
        else:
            t_stat, p_val = np.nan, np.nan

        # 【修改】：使用 SEM 而不是 STD
        six_year_results[param_str] = {
            'start_year': start_yr + 1,   # 转为 1-indexed 显示
            'years_used': n_actual_yrs,
            'exp_sum': exp_total_6yr,
            'base_sum': base_total_6yr,
            'ratio': ratio,
            'sem': np.std(per_rep_ratios, ddof=1) / np.sqrt(len(per_rep_ratios)),  # 使用SEM
            'n_reps': len(valid_rep_ratios),
            't_stat': t_stat,
            'p_value': p_val,
        }
    else:
        six_year_results[param_str] = None
        # 仍然记录 per-replicate 数据（虽无 exceedance，但散点图可显示为 0 或跳过）
        per_rep_ratios = []
        for rep_annual in annual_reps_all:
            per_rep_ratios.append(np.nan)
        all_raw_ratios.append((param_str, per_rep_ratios))

# ---- 文字汇总表 ----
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

# ---- p 值结果导出 Excel ----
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

# ---- 散点+均值+误差棒汇总图（参考 Visualize.py 的 draw_fig3_axis 风格）----
valid_params = [p for p in sorted_params_s2 if six_year_results[p] is not None]
if valid_params:
    # ax4 为上方 3-panel 大图的第三个子图（6 年反弹散点），此处直接在其上绘制
    x_pos = np.arange(len(valid_params))
    means = [six_year_results[p]['ratio'] for p in valid_params]
    sems = [six_year_results[p]['sem'] for p in valid_params]  # 使用 SEM
    raw_data = [dict(all_raw_ratios)[p] for p in valid_params]

    # --- 误差棒 (使用SEM) ---
    ax4.errorbar(x_pos, means, yerr=sems, fmt='none',
                 color=PLOT_STYLE["color_summary_mean"], ecolor=PLOT_STYLE["color_summary_mean"],
                 capsize=6, linewidth=2, zorder=4)

    # --- 均值短横线 ---
    ax4.hlines(means, x_pos - 0.15, x_pos + 0.15,
               colors=PLOT_STYLE["color_summary_mean"], linewidths=3.5, zorder=5,
               label='Experimental Average')

    # --- 散点（每重复一个点，x 方向加 jitter）---
    for i, ratios in enumerate(raw_data):
        valid_ratios = [v for v in ratios if not np.isnan(v)]
        if valid_ratios:
            x_jitter = np.random.uniform(i - 0.18, i + 0.18, size=len(valid_ratios))
            ax4.scatter(x_jitter, valid_ratios, color=PLOT_STYLE["color_exp_scatter"], alpha=0.4, s=20, zorder=3)

    # --- Baseline 参考线 ---
    ax4.axhline(1.0, color=PLOT_STYLE["color_base_bar"], linestyle='--', linewidth=1.5, zorder=1,
                label='Normalized Baseline')

    # --- 均值数值标注 + 显著性星号（星号加在 fold change 数值上方）---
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

    # --- 轴标签与样式（字号统一走顶部 PANEL3_STYLE 配置）---
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f'{p}' for p in valid_params])
    ax4.tick_params(axis='both', labelsize=PANEL3_STYLE["tick_fontsize"])
    ax4.set_ylabel('New Infections Fold Change',
                   fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=18)
    ax4.set_xlabel('Drive Homozygote Fitness', fontsize=PANEL3_STYLE["label_fontsize"], fontweight='bold', labelpad=12)
    ax4.set_ylim(0.5, 2.3)  # 顶部留白给显著性星号
    ax4.set_xlim(-0.5, len(valid_params) - 0.5)
    ax4.set_title('Total New Infections After Drive Failure (6 years)',
                  fontsize=PANEL3_STYLE["title_fontsize"], fontweight='bold',
                  pad=PANEL3_STYLE["title_pad"])
    ax4.grid(axis='y', alpha=0.3)

    # ===== 3-panel 整图统一布局与保存 =====
    # —— 先预量图例文字宽度，给右侧自绘图例块预留空间 ——
    #（figure 级自绘 artist 不被 tight_layout 感知，若不预留，axes 会撑满整宽、图例溢出画布）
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
    reserve = 0.03 + w_max + 0.022          # axes 右侧间隙 + 最宽图例文字 + 外框与安全余量

    plt.tight_layout(rect=[0, 0, 1 - reserve, 1])
    fig.subplots_adjust(hspace=PANEL3_STYLE["hspace"])   # 三图等距（ax1/ax3 都有 xlabel → 上下空隙对称）
    fig.align_ylabels([ax1, ax3, ax4])          # 三个 ylabel 竖直对齐

    # ===== 🚀 自绘右侧图例块（布局定稿后绘制，保证三块左边缘对齐）=====
    # 布局规则：
    #   ① frequency：文字在上、线段标志挪到各自文字的正下方
    #   ② fitness：标题 "Drive Homozygote Fitness:" 在上，参数线段左端与 "Drive" 开头对齐
    #   ③ ax4 图例块直接与上方两块左对齐
    ROW = 1.3 * FS / (72.0 * fig_h_in)   # 单行行高（figure fraction）
    SEG = 2.2 * FS / (72.0 * fig_w_in)   # 线段标志长度
    GAP = 0.5 * FS / (72.0 * fig_w_in)   # 线段标志与其右侧文字的间距
    PAD_X = 8 / (72.0 * fig_w_in)        # 图例外框内边距
    PAD_Y = 6 / (72.0 * fig_h_in)

    blocks = []   # 收集每块图例的 artist，最后统一加外框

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
        return p.x1 + PANEL3_STYLE["legend_gap"] * p.width   # axes 右边缘外 legend_gap 间隙处

    # —— 图1 (ax1)：frequency 文字 + 下方标志，然后 fitness 块 ——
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
    y -= 1.3 * ROW                       # 空一点再放 fitness 标题
    leg_text(x_r, y, 'Drive Homozygote Fitness:')
    for idx, p_str in enumerate(sorted_params_s2):
        y -= ROW
        leg_line(x_r, y, colors[idx], lw=3)
        leg_text(x_r + SEG + GAP, y, p_str)

    # —— 图3 (ax3)：fitness 标题 + 参数标志（线段左端与 "Drive" 开头对齐）——
    # 只列出该图实际绘制的参数（ax3 的柱状图仅画 SELECTED_PARAMS），
    # 颜色取该参数在 sorted_params_s2 中对应的 viridis 颜色，避免图例与柱子错配
    new_block()
    x_r = leg_x(ax3)
    y = ax3.get_position().y1 - 0.6 * ROW
    leg_text(x_r, y, 'Drive Homozygote Fitness:')
    for p_str in SELECTED_PARAMS:
        idx = sorted_params_s2.index(p_str)
        y -= ROW
        leg_line(x_r, y, colors[idx], lw=3)
        leg_text(x_r + SEG + GAP, y, p_str)

    # —— 图4 (ax4)：右移与上方两个图例块左对齐 ——
    new_block()
    x_r = leg_x(ax4)
    y = ax4.get_position().y1 - 0.6 * ROW
    leg_line(x_r, y, PLOT_STYLE["color_summary_mean"], lw=3.5)
    leg_text(x_r + SEG + GAP, y, 'Experimental Average')
    y -= ROW
    leg_line(x_r, y, PLOT_STYLE["color_base_bar"], linestyle='--')
    leg_text(x_r + SEG + GAP, y, 'Normalized Baseline')

    # —— 三块图例统一加白底黑边外框（紧贴各块内容包围盒，还原 legend 边框）——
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
