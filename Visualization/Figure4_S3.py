import os
import re
import glob
import math
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerLine2D
from scipy import stats

PLOT_STYLE = {
    "dpi": 300,

    "figsize_allele": (18, 14),
    "figsize_fig2": (28, 14),
    "figsize_fig3": (12, 7),
    "figsize_combined": (30, 28),

    "full_panel_top_row_height": 1.5,
    "full_panel_middle_space_height": 0.4,
    "full_panel_bottom_row_height": 3.7,
    "full_panel_hspace": 0.35,
    "full_panel_wspace": 0.18,
    "full_panel_margin_bottom": 0.10,
    "full_panel_margin_left": 0.08,
    "full_panel_margin_right": 0.88,
    "full_panel_margin_top": 0.96,
    "full_panel_top_legend_anchor": (0.91, 0.70),
    "full_panel_bottom_legend_anchor": (0.91, 0.25),

    "title_fontsize": 40,
    "label_fontsize": 44,
    "tick_fontsize": 32,
    "full_panel_agg_tick_fontsize": 40,
    "annotation_fontsize": 34,
    "title_pad_inf_impact": 24,
    "title_pad_bar": 24,
    "full_panel_bar_title_fontsize": 52,
    "full_panel_bar_title_pad": 36,
    "axis_labelpad": 20,
    "full_panel_ylabel_offset_x": 0.05,
    "full_panel_xlabel_gap_offset": 0.05,
    "full_panel_xlabel_bottom_offset": 0.05,

    "color_base_bar": 'black',
    "color_exp_scatter": 'navy',
    "color_summary_mean": 'crimson',
    "color_base_line": 'gray',
    "color_exp_line": 'red',
    "color_female_base": 'gray',
    "color_female_exp": 'blue',

    "freq_colors": {'wt': 'black', 'dr': 'red', 'r1': 'green', 'r2': 'orange'},

    "title_bar": "Total New Infections After Drive Failure (6 years)",
    "title_pop_dyn": "Failure Year {}",
    "title_inf_impact": "Failure Year {}",
    "ylabel_bar": "New Infections Fold Change",
    "xlabel_bar": "Failure Year",
}

BASE_DATA_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/1.Baseline/Baseline'
EXP_DATA_DIR = '/Users/yuehan/Documents/Aedes/Final/Data/3.Sup_Resurgence'
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))  

BURN_IN_WEEKS = 15
WEEKS_PER_YEAR = 52
TOTAL_YEARS = 20
WINDOW_SIZE = 7

PVALUE_EXCEL_NAME = f'p_values_total_infections_{WINDOW_SIZE}yr_window.xlsx'
PVALUE_TEST_POPMEAN = 1.0

COL_NEW_INFECTION = 6
COL_INTRO_CASE = 12
COL_FERTILE_FEMALE = 3
COL_NATIVE_WEEKLY = 13
COL_FREQS = {'wt': 14, 'dr': 15, 'r1': 16, 'r2': 17}



def get_annual_replicates(file_list):
    all_reps_annual = []
    for f in file_list:
        df = pd.read_excel(f, header=0)
        native_weekly = df.iloc[:, COL_NATIVE_WEEKLY]
        usable = native_weekly.iloc[BURN_IN_WEEKS:BURN_IN_WEEKS + TOTAL_YEARS * WEEKS_PER_YEAR].values
        reshaped = usable[:TOTAL_YEARS * WEEKS_PER_YEAR].reshape(TOTAL_YEARS, WEEKS_PER_YEAR)
        all_reps_annual.append(reshaped.sum(axis=1))
    return np.array(all_reps_annual)


def process_annual_cases(file_list):
    stacked = get_annual_replicates(file_list)
    mean_v = np.mean(stacked, axis=0)
    low_v = np.percentile(stacked, 10, axis=0)
    high_v = np.percentile(stacked, 90, axis=0)
    return mean_v, low_v, high_v


def load_mean_only(file_list):
    dfs = [pd.read_excel(f, header=0) for f in file_list]
    stacked = np.stack([df.values for df in dfs], axis=0)
    return np.mean(stacked, axis=0)


class VerticalLineHandler(HandlerLine2D):

    def create_artists(self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans):
        artists = super().create_artists(legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans)
        for a in artists:
            xd = a.get_xdata()
            if len(xd) >= 2:
                cx = (xd[0] + xd[-1]) / 2
                a.set_xdata([cx, cx])
                a.set_ydata([ydescent, ydescent + height])
        return artists


class FailureYearHandle(Line2D):
    pass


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



def draw_fig2_axis(ax, fail_year, years_axis, base_mean, base_low, base_high, exp_mean, exp_low, exp_high,
                   show_xlabel=True, show_ylabel=True):
    ax.fill_between(years_axis, base_low, base_high, color=PLOT_STYLE["color_base_line"], alpha=0.15,
                    label='Baseline 10-90% Range')
    ax.plot(years_axis, base_mean, color=PLOT_STYLE["color_base_line"], linestyle='--', marker='x',
            label='Baseline Average')

    ax.fill_between(years_axis, exp_low, exp_high, color=PLOT_STYLE["color_exp_line"], alpha=0.2,
                    label='Drive 10-90% Range')
    ax.plot(years_axis, exp_mean, color=PLOT_STYLE["color_exp_line"], marker='o', linewidth=2, label='Drive Average')

    _ln = ax.axvline(x=fail_year, color='black', linestyle=':', label='Failure Year')
    _ln.__class__ = FailureYearHandle

    ax.set_ylim(0, 800)

    ax.set_title(PLOT_STYLE["title_inf_impact"].format(fail_year),
                 fontsize=PLOT_STYLE["title_fontsize"],
                 pad=PLOT_STYLE["title_pad_inf_impact"])
    if show_xlabel:
        ax.set_xlabel("Year", fontsize=PLOT_STYLE["label_fontsize"],
                      labelpad=PLOT_STYLE["axis_labelpad"])
    if show_ylabel:
        ax.set_ylabel("Annual New Cases", fontsize=PLOT_STYLE["label_fontsize"],
                      labelpad=PLOT_STYLE["axis_labelpad"])
    ax.set_xticks(years_axis[1::2])
    ax.tick_params(labelsize=PLOT_STYLE["tick_fontsize"])
    ax.grid(axis='y', alpha=0.3)


def draw_fig3_axis(ax, summary_years, summary_means, summary_sems, summary_raw_points, summary_pvals=None,
                   tick_fontsize=None, title_fontsize=None, title_pad=None, title_fontweight='normal'):
    tick_fs = tick_fontsize if tick_fontsize is not None else PLOT_STYLE["tick_fontsize"]
    x_pos = np.arange(len(summary_years))

    ax.errorbar(x_pos, summary_means, yerr=summary_sems, fmt='none',
                color=PLOT_STYLE["color_summary_mean"], ecolor=PLOT_STYLE["color_summary_mean"],
                capsize=6, linewidth=2, zorder=4)

    ax.hlines(summary_means, x_pos - 0.15, x_pos + 0.15,
              colors=PLOT_STYLE["color_summary_mean"], linewidths=3.5, zorder=5,
              label='Experimental Average')

    for i, data_points in enumerate(summary_raw_points):
        x_jitter = np.random.uniform(i - 0.18, i + 0.18, size=len(data_points))
        ax.scatter(x_jitter, data_points, color=PLOT_STYLE["color_exp_scatter"], alpha=0.4, s=20, zorder=3)

    ax.axhline(1, color=PLOT_STYLE["color_base_bar"], linestyle='--', linewidth=1.5, zorder=1,
               label='Normalized Baseline')

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Year {y}" for y in summary_years], fontsize=tick_fs)
    ax.tick_params(axis='y', labelsize=tick_fs)

    ax.set_xlabel(PLOT_STYLE["xlabel_bar"], fontsize=PLOT_STYLE["label_fontsize"],
                  labelpad=PLOT_STYLE["axis_labelpad"])
    ax.set_ylabel(PLOT_STYLE["ylabel_bar"].format(WINDOW_SIZE), fontsize=PLOT_STYLE["label_fontsize"],
                  labelpad=PLOT_STYLE["axis_labelpad"])
    ax.set_title(PLOT_STYLE["title_bar"],
                 fontsize=title_fontsize if title_fontsize is not None else PLOT_STYLE["title_fontsize"],
                 pad=title_pad if title_pad is not None else PLOT_STYLE["title_pad_bar"],
                 fontweight=title_fontweight)
    ax.grid(axis='y', alpha=0.3)

    y_lo, y_hi = ax.get_ylim()
    ax.set_ylim(y_lo, y_hi + 0.15 * (y_hi - y_lo))

    for i, m in enumerate(summary_means):
        ax.text(i, 0.88, f'{m:.2f}x',
                transform=ax.get_xaxis_transform(),
                ha='center', va='top',
                color=PLOT_STYLE["color_summary_mean"],
                fontsize=PLOT_STYLE["annotation_fontsize"], fontweight='bold', zorder=5)
        if summary_pvals is not None:
            star = p_to_stars(summary_pvals[i])
            if star:
                ax.text(i, 0.975, star,
                        transform=ax.get_xaxis_transform(),
                        ha='center', va='top',
                        color='black',
                        fontsize=PLOT_STYLE["annotation_fontsize"], fontweight='bold', zorder=5)



if __name__ == "__main__":
    CACHE_FILE = os.path.join(OUTPUT_DIR, ".processed_data.pkl")
    ncols = 3

    cached_data = None
    if os.path.exists(CACHE_FILE):
        ans = input("Use cached data? (y/n): ").strip().lower()
        if ans == 'y':
            print("Loading cached data...")
            with open(CACHE_FILE, 'rb') as f:
                cached_data = pickle.load(f)

    if cached_data is not None:
        base_mean_cases = cached_data['base_mean_cases']
        base_low_cases = cached_data['base_low_cases']
        base_high_cases = cached_data['base_high_cases']
        base_full_mean = cached_data['base_full_mean']
        base_reps_annual = cached_data['base_reps_annual']
        fig2_data_list = cached_data['fig2_data_list']
        summary_years = cached_data['summary_years']
        summary_means = cached_data['summary_means']
        summary_sems = cached_data['summary_sems']
        summary_raw_points = cached_data['summary_raw_points']
        allele_data_list = cached_data['allele_data_list']
        weeks_axis = cached_data['weeks_axis']
        years_axis = cached_data['years_axis']
    else:
        print("Loading Baseline data...")
        base_files = glob.glob(os.path.join(BASE_DATA_DIR, '*.xlsx'))
        base_mean_cases, base_low_cases, base_high_cases = process_annual_cases(base_files)
        base_full_mean = load_mean_only(base_files)
        base_reps_annual = get_annual_replicates(base_files)

        print("Scanning Experimental data...")
        exp_files = glob.glob(os.path.join(EXP_DATA_DIR, 'sup_*.xlsx'))
        exp_groups = {}
        for f in exp_files:
            m = re.match(r'sup_r1_intro_(\d+)', os.path.basename(f))
            if m:
                yr = int(m.group(1))
                exp_groups.setdefault(yr, []).append(f)

        summary_years, summary_means, summary_sems, summary_raw_points = [], [], [], []
        fig2_data_list = []
        allele_data_list = []

        weeks_axis = np.arange(BURN_IN_WEEKS, BURN_IN_WEEKS + TOTAL_YEARS * WEEKS_PER_YEAR)
        years_axis = np.arange(1, TOTAL_YEARS + 1)

        print(f"\n{'Year':<10} | {'Base Mean':<12} | {'Exp Mean':<12} | {'Exp Var':<12} | {'Norm Increase'}")
        print("-" * 75)

        for fail_year, files in sorted(exp_groups.items()):
            exp_mean_cases, exp_low_cases, exp_high_cases = process_annual_cases(files)
            exp_full_mean = load_mean_only(files)
            exp_reps_annual = get_annual_replicates(files)

            fig2_data_list.append({
                'fail_year': fail_year,
                'exp_mean_cases': exp_mean_cases,
                'exp_low_cases': exp_low_cases,
                'exp_high_cases': exp_high_cases
            })
            allele_data_list.append({
                'fail_year': fail_year,
                'exp_full_mean': exp_full_mean
            })

            start_idx = fail_year + 1
            end_idx = min(fail_year + WINDOW_SIZE, TOTAL_YEARS)
            base_window_means = base_reps_annual[:, start_idx:end_idx].mean(axis=1)
            exp_window_means = exp_reps_annual[:, start_idx:end_idx].mean(axis=1)
            norm_factor = np.mean(base_window_means)
            norm_exp_data = exp_window_means / norm_factor

            summary_years.append(fail_year)
            summary_means.append(np.mean(norm_exp_data))
            summary_sems.append(np.std(norm_exp_data, ddof=1) / np.sqrt(len(norm_exp_data)))
            summary_raw_points.append(norm_exp_data)
            print(
                f"{fail_year:<10} | {norm_factor:<12.2f} | {np.mean(exp_window_means):<12.2f} | {np.var(exp_window_means):<12.2f} | {np.mean(norm_exp_data):.2f}x")

        with open(CACHE_FILE, 'wb') as f:
            pickle.dump({
                'base_mean_cases': base_mean_cases,
                'base_low_cases': base_low_cases,
                'base_high_cases': base_high_cases,
                'base_full_mean': base_full_mean,
                'base_reps_annual': base_reps_annual,
                'fig2_data_list': fig2_data_list,
                'summary_years': summary_years,
                'summary_means': summary_means,
                'summary_sems': summary_sems,
                'summary_raw_points': summary_raw_points,
                'allele_data_list': allele_data_list,
                'weeks_axis': weeks_axis,
                'years_axis': years_axis,
            }, f)
        print(f"Cached -> {CACHE_FILE}")

    summary_pvals = []
    summary_tstats = []
    for data_points in summary_raw_points:
        vals = np.asarray(data_points, dtype=float)
        if len(vals) >= 2 and np.std(vals, ddof=1) > 0:
            t_stat, p_val = stats.ttest_1samp(vals, popmean=PVALUE_TEST_POPMEAN)
        else:
            t_stat, p_val = np.nan, np.nan
        summary_tstats.append(t_stat)
        summary_pvals.append(p_val)

    print(f"\n{'Failure Yr':<12}{'n':<6}{'Fold Change':<14}{'SEM':<10}{'p-value':<12}{'Sig':<6}")
    print("-" * 60)
    excel_rows = []
    excel_rep_rows = []
    for yr, m, s, t_st, pv, pts in zip(summary_years, summary_means, summary_sems,
                                       summary_tstats, summary_pvals, summary_raw_points):
        print(f"{yr:<12}{len(pts):<6}{m:<14.4f}{s:<10.4f}{pv:<12.4g}{p_to_stars(pv):<6}")
        excel_rows.append({
            'Failure Year': yr,
            'n (replicates)': len(pts),
            'Mean Fold Change': m,
            'SEM': s,
            't statistic (one-sample t-test vs 1.0)': t_st,
            'p-value (one-sample t-test vs 1.0)': pv,
            'Significance': p_to_stars(pv),
        })
        for rep_i, v in enumerate(pts):
            excel_rep_rows.append({'Failure Year': yr, 'Replicate': rep_i + 1, 'Fold Change': v})

    with pd.ExcelWriter(os.path.join(OUTPUT_DIR, PVALUE_EXCEL_NAME), engine='openpyxl') as writer:
        pd.DataFrame(excel_rows).to_excel(writer, sheet_name='p-values', index=False)
        pd.DataFrame(excel_rep_rows).to_excel(writer, sheet_name='per-replicate fold change', index=False)
    print(f"\n✓ p 值结果已导出 Excel: {PVALUE_EXCEL_NAME}"
          f"（星号惯例: ns p≥0.05, * p<0.05, ** p<0.01, *** p<0.001）")

    print("Generating Allele combined figure...")
    nrows_allele = 3
    ncols_allele = 2
    fig_allele, axes_allele = plt.subplots(
        nrows_allele, ncols_allele, figsize=PLOT_STYLE["figsize_allele"], dpi=PLOT_STYLE["dpi"])
    axes_allele_flat = axes_allele.flatten()
    ax2_list = []

    for i, ad in enumerate(allele_data_list):
        ax1 = axes_allele_flat[i]
        ax2 = ax1.twinx()
        ax2_list.append(ax2)
        fail_year = ad['fail_year']
        exp_fm = ad['exp_full_mean']
        w = weeks_axis

        ax1.plot(w, exp_fm[BURN_IN_WEEKS:len(w) + BURN_IN_WEEKS, COL_FERTILE_FEMALE],
                 color=PLOT_STYLE["color_female_exp"], label='Drive Fertile Female')
        ax1.plot(w, base_full_mean[BURN_IN_WEEKS:len(w) + BURN_IN_WEEKS, COL_FERTILE_FEMALE],
                 color=PLOT_STYLE["color_female_base"], linestyle=':', alpha=0.5, label='Baseline Fertile')
        for name, idx in COL_FREQS.items():
            ax2.plot(w, exp_fm[BURN_IN_WEEKS:len(w) + BURN_IN_WEEKS, idx],
                     label=f'Freq: {name}', linestyle='--', color=PLOT_STYLE["freq_colors"][name], alpha=0.8)

        ax1.set_title(PLOT_STYLE["title_pop_dyn"].format(fail_year), fontsize=PLOT_STYLE["title_fontsize"])
        ax1.tick_params(labelsize=PLOT_STYLE["tick_fontsize"])
        ax2.tick_params(labelsize=PLOT_STYLE["tick_fontsize"])

    for i in range(len(allele_data_list), len(axes_allele_flat)):
        axes_allele_flat[i].set_visible(False)

    fig_allele.text(0.5, 0.02, 'Week', ha='center', va='bottom',
                    fontsize=PLOT_STYLE["label_fontsize"])
    fig_allele.text(0.03, 0.5, 'Fertile Females', ha='center', va='center',
                    rotation=90, fontsize=PLOT_STYLE["label_fontsize"])
    fig_allele.text(0.97, 0.5, 'Allele Frequency', ha='center', va='center',
                    rotation=270, fontsize=PLOT_STYLE["label_fontsize"])

    h1, l1 = axes_allele_flat[0].get_legend_handles_labels()
    h2, l2 = ax2_list[0].get_legend_handles_labels()
    fig_allele.legend(h1 + h2, l1 + l2, loc='upper center',
                      bbox_to_anchor=(0.5, -0.06),
                      fontsize=PLOT_STYLE["annotation_fontsize"], ncol=4, borderaxespad=0)
    fig_allele.subplots_adjust(left=0.12, right=0.88, bottom=0.12, top=0.95,
                               hspace=0.45, wspace=0.35)
    plt.savefig(os.path.join(OUTPUT_DIR, "Allele_All_Years.png"), bbox_inches='tight', pil_kwargs={'compress_level': 1})
    plt.close(fig_allele)

    print("Generating Infection Impact figure...")
    num_subplots = len(fig2_data_list)
    nrows_fig2 = math.ceil(num_subplots / ncols)

    fig2, axes2 = plt.subplots(nrows_fig2, ncols, figsize=PLOT_STYLE["figsize_fig2"], dpi=PLOT_STYLE["dpi"])
    axes2_flat = axes2.flatten()

    for i, data in enumerate(fig2_data_list):
        row, col = divmod(i, ncols)
        draw_fig2_axis(axes2_flat[i], data['fail_year'], years_axis,
                       base_mean_cases, base_low_cases, base_high_cases,
                       data['exp_mean_cases'], data['exp_low_cases'], data['exp_high_cases'],
                       show_xlabel=(row == nrows_fig2 - 1),
                       show_ylabel=(col == 0))

    for i in range(num_subplots, len(axes2_flat)):
        axes2_flat[i].set_visible(False)

    handles2, labels2 = axes2_flat[0].get_legend_handles_labels()
    fig2.legend(handles2, labels2, loc='upper center', bbox_to_anchor=(0.5, -0.06),
                fontsize=PLOT_STYLE["annotation_fontsize"], ncol=5, borderaxespad=0,
                handler_map={FailureYearHandle: VerticalLineHandler()})
    fig2.subplots_adjust(bottom=0.12, left=0.06, hspace=0.35, wspace=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "Infection_Impact_All_Years.png"), bbox_inches='tight', pil_kwargs={'compress_level': 1})
    plt.close(fig2)

    print("Generating Aggregated Summary figure...")
    fig3, ax3 = plt.subplots(figsize=PLOT_STYLE["figsize_fig3"], dpi=PLOT_STYLE["dpi"])
    draw_fig3_axis(ax3, summary_years, summary_means, summary_sems, summary_raw_points, summary_pvals)

    handles3, labels3 = ax3.get_legend_handles_labels()
    ax3.legend(handles3, labels3, loc='upper center', bbox_to_anchor=(0.5, -0.20),
               fontsize=PLOT_STYLE["annotation_fontsize"], ncol=2, borderaxespad=0)
    fig3.subplots_adjust(bottom=0.28, left=0.14, right=0.95, top=0.92)
    plt.savefig(os.path.join(OUTPUT_DIR, "Combined_Failure_Analysis_Line.png"), bbox_inches='tight', pil_kwargs={'compress_level': 1})
    plt.close(fig3)

    print("Generating Full Panel figure...")
    fig_combined = plt.figure(figsize=PLOT_STYLE["figsize_combined"], dpi=PLOT_STYLE["dpi"])
    gs = GridSpec(nrows_fig2 + 2, ncols, figure=fig_combined,
                  height_ratios=[PLOT_STYLE["full_panel_top_row_height"]] * nrows_fig2 + [
                      PLOT_STYLE["full_panel_middle_space_height"],
                      PLOT_STYLE["full_panel_bottom_row_height"],
                  ])

    combo_handles2, combo_labels2 = None, None

    for i, data in enumerate(fig2_data_list):
        row, col = divmod(i, ncols)
        ax = fig_combined.add_subplot(gs[row, col])
        draw_fig2_axis(ax, data['fail_year'], years_axis,
                       base_mean_cases, base_low_cases, base_high_cases,
                       data['exp_mean_cases'], data['exp_low_cases'], data['exp_high_cases'],
                       show_xlabel=False,
                       show_ylabel=False)
        if i == 0:
            combo_handles2, combo_labels2 = ax.get_legend_handles_labels()

    ax_combo_f3 = fig_combined.add_subplot(gs[nrows_fig2 + 1, :])
    draw_fig3_axis(ax_combo_f3, summary_years, summary_means, summary_sems, summary_raw_points, summary_pvals,
                   tick_fontsize=PLOT_STYLE["full_panel_agg_tick_fontsize"],
                   title_fontsize=PLOT_STYLE["full_panel_bar_title_fontsize"],
                   title_pad=PLOT_STYLE["full_panel_bar_title_pad"],
                   title_fontweight='bold')
    combo_handles3, combo_labels3 = ax_combo_f3.get_legend_handles_labels()

    ax_combo_f3.set_ylabel('')
    ax_combo_f3.set_xlabel('')

    leg_top = fig_combined.legend(
        combo_handles2, combo_labels2, loc='center left',
        bbox_to_anchor=PLOT_STYLE["full_panel_top_legend_anchor"],
        fontsize=PLOT_STYLE["annotation_fontsize"],
        ncol=1, borderaxespad=0,
        handler_map={FailureYearHandle: VerticalLineHandler()})
    fig_combined.add_artist(leg_top)
    fig_combined.legend(
        combo_handles3, combo_labels3, loc='center left',
        bbox_to_anchor=PLOT_STYLE["full_panel_bottom_legend_anchor"],
        fontsize=PLOT_STYLE["annotation_fontsize"],
        ncol=1, borderaxespad=0)

    fig_combined.subplots_adjust(
        bottom=PLOT_STYLE["full_panel_margin_bottom"],
        left=PLOT_STYLE["full_panel_margin_left"],
        right=PLOT_STYLE["full_panel_margin_right"],
        top=PLOT_STYLE["full_panel_margin_top"],
        hspace=PLOT_STYLE["full_panel_hspace"],
        wspace=PLOT_STYLE["full_panel_wspace"])

    inf_axes = fig_combined.axes[:6]
    agg_ax = fig_combined.axes[6]

    left   = min(ax.get_position().x0 for ax in inf_axes)
    right  = max(ax.get_position().x1 for ax in inf_axes)
    top    = max(ax.get_position().y1 for ax in inf_axes)
    bottom = min(ax.get_position().y0 for ax in inf_axes)
    agg_top = agg_ax.get_position().y1
    agg_bot = agg_ax.get_position().y0

    ylabel_x = left - PLOT_STYLE["full_panel_ylabel_offset_x"]

    fig_combined.text(
        ylabel_x, (bottom + top) / 2, 'Annual New Cases',
        ha='right', va='center', rotation=90,
        fontsize=PLOT_STYLE["label_fontsize"], fontweight='bold')

    fig_combined.text(
        ylabel_x, (agg_bot + agg_top) / 2,
        PLOT_STYLE["ylabel_bar"].format(WINDOW_SIZE),
        ha='right', va='center', rotation=90,
        fontsize=PLOT_STYLE["label_fontsize"], fontweight='bold')

    fig_combined.text(
        (left + right) / 2,
        bottom - PLOT_STYLE["full_panel_xlabel_gap_offset"],
        'Year',
        ha='center', va='top',
        fontsize=PLOT_STYLE["label_fontsize"], fontweight='bold')

    fig_combined.text(
        (left + right) / 2, agg_bot - PLOT_STYLE["full_panel_xlabel_bottom_offset"],
        PLOT_STYLE["xlabel_bar"],
        ha='center', va='top',
        fontsize=PLOT_STYLE["label_fontsize"], fontweight='bold')

    plt.savefig(os.path.join(OUTPUT_DIR, "Full_Panel_Summary.png"), bbox_inches='tight', pil_kwargs={'compress_level': 1})
    plt.close(fig_combined)

    print("Done! All figures generated successfully.")