import os
import glob
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import seaborn as sns

EXP_DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# Baseline 数据目录：优先用同仓库内的 Data/1.Baseline/Baseline，
# 找不到时再回退到旧版本的绝对路径。
_PROJECT_DIR = os.path.dirname(os.path.dirname(EXP_DATA_DIR))  # .../Final/Data
_BASELINE_CANDIDATES = [
    os.path.join(_PROJECT_DIR, '1.Baseline', 'Baseline'),
    '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline',
]


def resolve_base_data_dir():
    for path in _BASELINE_CANDIDATES:
        if glob.glob(os.path.join(path, '*.xlsx')):
            return path
    return _BASELINE_CANDIDATES[0]


BASE_DATA_DIR = resolve_base_data_dir()

TITLE_FONTSIZE = 25
LABEL_FONTSIZE = 25
LABEL_PAD = 10
TICK_FONTSIZE = 18
TEXT_FONTSIZE = 10
CBAR_FONTSIZE = 20

FIG1_TITLE = "Population Outcomes"
FIG1_XLABEL = "Drive Conversion Rate"
FIG1_YLABEL = "Female Heterozygote Fitness"

FIG2_TITLE = "New Infections (20 Years)"
FIG2_XLABEL = "Drive Conversion Rate"
FIG2_YLABEL = "Female Heterozygote Fitness"

FIG3_TITLE = "Annual New Infections (Last 10 Years)"
FIG3_XLABEL = "Drive Conversion Rate"
FIG3_YLABEL = "Female Heterozygote Fitness"

FIG_SIZE = (12, 8)
HEATMAP_RECT = [0.10, 0.14, 0.72, 0.76]
CBAR_RECT = [0.75, 0.08, 0.03, 0.84]

SUPPRESSION_THRESHOLD = 1055
LAST_10_YEARS_WEEKS = 520
WEEKS_MAX = 1040
RED_FOCUS_MAX = 200
RED_FOCUS_FRACTION = 0.85


def get_text_color(bg_color):
    r, g, b = bg_color[:3]
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return 'white' if luminance < 0.5 else 'black'


def weeks_to_rdbu_position(weeks):
    weeks = np.clip(weeks, 1, WEEKS_MAX)
    if weeks <= RED_FOCUS_MAX:
        pct = (weeks - 1) / (RED_FOCUS_MAX - 1) * RED_FOCUS_FRACTION
    else:
        pct = RED_FOCUS_FRACTION + (weeks - RED_FOCUS_MAX) / (WEEKS_MAX - RED_FOCUS_MAX) * (1 - RED_FOCUS_FRACTION)
    return 1.0 - 0.5 * pct


def weeks_to_cbar_value(weeks):
    return 2 * weeks_to_rdbu_position(weeks) - 1


def calculate_baseline_means():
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


def process_data():
    file_list = glob.glob(os.path.join(EXP_DATA_DIR, "sup_no_r1_*.xlsx"))
    results = {}
    max_success_found = 0

    if not file_list:
        return None, 0

    for file in file_list:
        parts = os.path.basename(file).split('_')
        try:
            conv = float(parts[3])
            fit = float(parts[4])
        except (IndexError, ValueError):
            continue

        param_key = (conv, fit)
        if param_key not in results:
            results[param_key] = {
                'success_gens': [],
                'fail_females': [],
                'infections': [],
                'late_annual_infections': []
            }

        df = pd.read_excel(file, header=0)
        max_gen = df.iloc[:, 0].max()
        infection_sum = df.iloc[15:, 13].sum()
        late_window_start = SUPPRESSION_THRESHOLD - LAST_10_YEARS_WEEKS
        late_window = df[(df.iloc[:, 0] > late_window_start) & (df.iloc[:, 0] <= SUPPRESSION_THRESHOLD)]
        late_annual_infection = late_window.iloc[:, 13].sum() / (LAST_10_YEARS_WEEKS / 52)

        if max_gen >= SUPPRESSION_THRESHOLD:
            avg_female = df.iloc[-520:, 3].mean()
            results[param_key]['fail_females'].append(avg_female)
        else:
            suppression_weeks = max_gen - 15
            results[param_key]['success_gens'].append(suppression_weeks)
            if suppression_weeks > max_success_found:
                max_success_found = suppression_weeks

        results[param_key]['infections'].append(infection_sum)
        results[param_key]['late_annual_infections'].append(late_annual_infection)

    return results, max_success_found


def draw_plots(results, actual_max_gen, base_female_mean, base_inf_mean):
    convs = sorted(list(set(k[0] for k in results.keys())))
    fits = sorted(list(set(k[1] for k in results.keys())))

    cmap_rdbu = plt.cm.RdBu_r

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

                ax1.add_patch(mpatches.Polygon([(x, y), (x, y + 1), (x + 1, y)], facecolor=b_color, edgecolor='white',
                                               linewidth=0.5))
                ax1.add_patch(
                    mpatches.Polygon([(x + 1, y), (x, y + 1), (x + 1, y + 1)], facecolor=r_color, edgecolor='white',
                                     linewidth=0.5))

                ax1.text(x + 0.25, y + 0.35, f"{b_val:.0f}", ha='center', va='center', fontsize=TEXT_FONTSIZE - 1,
                         color=get_text_color(b_color))
                ax1.text(x + 0.75, y + 0.65, f"{r_val:.0f}", ha='center', va='center', fontsize=TEXT_FONTSIZE - 1,
                         color=get_text_color(r_color))

    ax1.set_xticks(np.arange(len(convs))[::2] + 0.5)
    ax1.set_xticklabels(convs[::2], fontsize=TICK_FONTSIZE)
    ax1.set_yticks(np.arange(len(fits))[::2] + 0.5)
    ax1.set_yticklabels(fits[::2], fontsize=TICK_FONTSIZE, rotation=0)

    ax1.set_xlabel(FIG1_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_ylabel(FIG1_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax1.set_title(FIG1_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', y=1.03)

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

    ax2.invert_yaxis()
    ax2.set_xlabel(FIG2_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_ylabel(FIG2_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax2.set_title(FIG2_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', y=1.03)

    ax2.set_xticks(np.arange(len(convs))[::2] + 0.5)
    ax2.set_xticklabels(convs[::2], fontsize=TICK_FONTSIZE)
    ax2.set_yticks(np.arange(len(fits))[::2] + 0.5)
    ax2.set_yticklabels(fits[::2], fontsize=TICK_FONTSIZE, rotation=0)
    ax2.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig2.savefig(os.path.join(EXP_DATA_DIR, "heatmap_infections_v3.png"), dpi=300)
    plt.close(fig2)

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
        vmax=300,#max(base_inf_mean / 20, late_inf_matrix.max()),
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

    ax3.invert_yaxis()
    ax3.set_xlabel(FIG3_XLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax3.set_ylabel(FIG3_YLABEL, fontsize=LABEL_FONTSIZE, labelpad=LABEL_PAD)
    ax3.set_title(FIG3_TITLE, fontsize=TITLE_FONTSIZE, fontweight='bold', y=1.03)

    ax3.set_xticks(np.arange(len(convs))[::2] + 0.5)
    ax3.set_xticklabels(convs[::2], fontsize=TICK_FONTSIZE)
    ax3.set_yticks(np.arange(len(fits))[::2] + 0.5)
    ax3.set_yticklabels(fits[::2], fontsize=TICK_FONTSIZE, rotation=0)
    ax3.tick_params(axis='both', labelsize=TICK_FONTSIZE)

    fig3.savefig(os.path.join(EXP_DATA_DIR, "heatmap_late_annual_infections.png"), dpi=300)
    plt.close(fig3)


if __name__ == "__main__":
    print("正在计算 Baseline 均值...")
    calculated_female_mean, calculated_inf_mean = calculate_baseline_means()
    print(f"✅ Baseline 计算完成! \nFertile Female均值: {calculated_female_mean:.2f}\nNative Infections均值: {calculated_inf_mean:.2f}")

    print("\n正在处理实验组数据并绘图...")
    data_results, actual_max = process_data()
    if data_results:
        draw_plots(data_results, actual_max, calculated_female_mean, calculated_inf_mean)
        print(f"🎉 绘图完成！色彩已优化为绝对纯白无缝过渡。")
