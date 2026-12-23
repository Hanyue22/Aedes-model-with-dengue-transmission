import glob
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FILE_PATTERN = "r1_shooter_40*.xlsx"
COL_FERTILE_FEMALE = 3
COL_WT = 14
COL_DR = 15
COL_R1 = 16
COL_R2 = 17
COL_SHOOTER = 18

LABEL_FONTSIZE = 18
TICK_FONTSIZE = 16
TITLE_FONTSIZE = 20
LEGEND_FONTSIZE = 16
LABELPAD = 12
LINE_WIDTH = 2.0
FIG_SIZE_SINGLE = (14, 6)
FIG_SIZE_COMBINED = (14, 12.1)

script_dir = os.path.dirname(os.path.abspath(__file__))
files = sorted([
    f for f in glob.glob(os.path.join(script_dir, FILE_PATTERN))
    if not os.path.basename(f).startswith('~$')
])

if not files:
    raise FileNotFoundError(f"在 {script_dir} 下没有找到匹配 '{FILE_PATTERN}' 的文件！")

print(f"📂 找到 {len(files)} 个文件:")
for f in files:
    print(f"   - {os.path.basename(f)}")

dfs = [pd.read_excel(f, header=0) for f in files]

stacked = np.stack([df.values for df in dfs], axis=0)
mean_vals = stacked.mean(axis=0)
df_mean = pd.DataFrame(mean_vals, columns=dfs[0].columns)

weeks = df_mean.index.values[15:] - 15

fertile_female = df_mean.iloc[15:, COL_FERTILE_FEMALE]
wt = df_mean.iloc[15:, COL_WT]
dr = df_mean.iloc[15:, COL_DR]
r1 = df_mean.iloc[15:, COL_R1]
r2 = df_mean.iloc[15:, COL_R2]
shooter = df_mean.iloc[15:, COL_SHOOTER]

print(f"✓ 数据加载完成，共 {len(df_mean)} 行，{len(dfs)} 个重复实验取均值")

BASELINE_DIR = os.path.join(os.path.dirname(os.path.dirname(script_dir)),
                            '1.Baseline', 'Baseline')

baseline_weeks = None
baseline_ff = None
baseline_files = sorted(glob.glob(os.path.join(BASELINE_DIR, 'base*.xlsx')))
if baseline_files:
    base_series = []
    for bf in baseline_files:
        df_base = pd.read_excel(bf, header=0)
        base_series.append(df_base.iloc[15:, COL_FERTILE_FEMALE].reset_index(drop=True))
    base_mean_ff = pd.concat(base_series, axis=1).mean(axis=1)
    n_weeks = min(len(weeks), len(base_mean_ff))
    baseline_weeks = np.arange(1, n_weeks + 1)
    baseline_ff = base_mean_ff.values[:n_weeks]
    print(f"✓ Baseline 曲线已加载：{len(baseline_files)} 个文件，{n_weeks} 周")
else:
    print(f"⚠ 未找到 Baseline 文件（{BASELINE_DIR}），图1 将不绘制 baseline 虚线")

fig1, ax1 = plt.subplots(figsize=FIG_SIZE_SINGLE, dpi=300)
ax1.plot(weeks, fertile_female, color='steelblue', linewidth=LINE_WIDTH,
         label='R1 Shooter')
if baseline_ff is not None:
    ax1.plot(baseline_weeks, baseline_ff, color='gray', linestyle='--',
             linewidth=LINE_WIDTH, label='Baseline')
ax1.set_xlabel('Week', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
ax1.set_ylabel('Fertile Female Population', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
ax1.set_title('Fertile Female Population over Time (R1 Shooter, Fitness=0.4)',
              fontsize=TITLE_FONTSIZE, fontweight='bold')
ax1.tick_params(labelsize=TICK_FONTSIZE)
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=LEGEND_FONTSIZE, loc='upper right', frameon=True)
fig1.tight_layout()
out1 = os.path.join(script_dir, 'fertile_female.png')
fig1.savefig(out1, dpi=300)
plt.close(fig1)
print(f"✓ 图1 已保存: {out1}")

fig2, ax2 = plt.subplots(figsize=FIG_SIZE_SINGLE, dpi=300)
ax2.plot(weeks, wt, label='Wild-type', linewidth=LINE_WIDTH)
ax2.plot(weeks, dr, label='Drive', linewidth=LINE_WIDTH)
ax2.plot(weeks, r1, label='Functional resistance', linewidth=LINE_WIDTH)
ax2.plot(weeks, r2, label='Nonfunctional resistance', linewidth=LINE_WIDTH)
ax2.plot(weeks, shooter, label='DR_V2', linewidth=LINE_WIDTH)
ax2.set_xlabel('Week', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
ax2.set_ylabel('Frequency', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
ax2.set_title(' ', fontsize=TITLE_FONTSIZE, fontweight='bold')
ax2.tick_params(labelsize=TICK_FONTSIZE)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=LEGEND_FONTSIZE, bbox_to_anchor=(1.02, 1), loc='upper left',
           borderaxespad=0)
fig2.subplots_adjust(left=0.12, right=0.75)
out2 = os.path.join(script_dir, 'allele_frequencies.png')
fig2.savefig(out2, dpi=300, bbox_inches='tight')
plt.close(fig2)
print(f"✓ 图2 已保存: {out2}")

for idx, (df, fpath) in enumerate(zip(dfs, files)):
    rep_weeks = df.index.values[15:] - 15
    rep_label = os.path.basename(fpath).replace('.xlsx', '')

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=FIG_SIZE_COMBINED, dpi=300)

    ax_top.plot(rep_weeks, df.iloc[15:, COL_FERTILE_FEMALE], color='steelblue',
                linewidth=LINE_WIDTH, label='R1 Shooter')
    if baseline_ff is not None:
        ax_top.plot(baseline_weeks, baseline_ff, color='gray', linestyle='--',
                    linewidth=LINE_WIDTH, label='Baseline')
    ax_top.set_ylabel('Fertile Female Population', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
    ax_top.set_title(" ", fontsize=TITLE_FONTSIZE, fontweight='bold')
    ax_top.tick_params(labelsize=TICK_FONTSIZE)
    ax_top.set_xlim(0.5, 520.5)
    ax_top.grid(True, alpha=0.3)

    ax_bot.plot(rep_weeks, df.iloc[15:, COL_WT], label='Wild-type', linewidth=LINE_WIDTH)
    ax_bot.plot(rep_weeks, df.iloc[15:, COL_DR], label='Drive', linewidth=LINE_WIDTH)
    ax_bot.plot(rep_weeks, df.iloc[15:, COL_R1], label='Functional resistance', linewidth=LINE_WIDTH)
    ax_bot.plot(rep_weeks, df.iloc[15:, COL_R2], label='Nonfunctional resistance', linewidth=LINE_WIDTH)
    ax_bot.plot(rep_weeks, df.iloc[15:, COL_SHOOTER], label='DR_V2', linewidth=LINE_WIDTH)
    ax_bot.set_xlabel('Week', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
    ax_bot.set_xlim(0.5, 520.5)
    ax_bot.set_ylabel('Frequency', fontsize=LABEL_FONTSIZE, labelpad=LABELPAD)
    ax_bot.tick_params(labelsize=TICK_FONTSIZE)
    ax_bot.grid(True, alpha=0.3)
    ax_bot.legend(fontsize=LEGEND_FONTSIZE, bbox_to_anchor=(1.02, 1), loc='upper left',
                  borderaxespad=0)

    fig.subplots_adjust(left=0.15, right=0.75, hspace=0.3)
    ylabel_x = -0.1
    ax_top.yaxis.set_label_coords(ylabel_x, 0.5)
    ax_bot.yaxis.set_label_coords(ylabel_x, 0.5)
    out_rep = os.path.join(script_dir, f'rep{idx}_{rep_label}.png')
    fig.savefig(out_rep, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✓ rep{idx} 已保存: {out_rep}")

print("\n✨ 全部完成！")
