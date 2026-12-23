import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os
from matplotlib.patches import Patch

CONFIG = {
    "format": "png",
    "dpi": 300,
    "save": True,
    "show": False,

    "figsize": (15, 8),
    "figsize_combined": (15, 20),
    "figsize_horizontal": (30, 10),

    "title_size": 30,
    "axis_label_size": 27,
    "tick_label_size": 25,
    "legend_size": 28,

    "color_female": "red",
    "color_native": "darkblue",
    "color_range_weekly": "deepskyblue",
    "color_range_annual": "gray",
    "color_grid": "gray",

    "line_width": 2,
    "range_alpha_weekly": 0.4,
    "range_alpha_annual": 0.2,
    "grid_alpha": 0.5,
    "errorbar_alpha": 0.7,

    "ylim_female": (0, 70000),
    "ylim_cases": (0, 100),

    "capsize": 4,
    "elinewidth": 1,

    "col_female": 3,
    "col_native": 13,

    "file_pattern": "base*.xlsx",

    "weeks_per_year": 52,
    "total_years": 20,
    "year_start_week": 1,
}

C = CONFIG

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

xlsx_files = glob.glob(os.path.join(SCRIPT_DIR, C["file_pattern"]))
if not xlsx_files:
    raise FileNotFoundError(f"当前文件夹下未找到 {C['file_pattern']} 文件。")

baseline_sheets = {}
for f in xlsx_files:
    sheets = pd.read_excel(f, sheet_name=None)
    for name, sheet in sheets.items():
        baseline_sheets[f"{os.path.basename(f)}::{name}"] = sheet

data = pd.concat(
    [sheet.iloc[15:, C["col_native"]].reset_index(drop=True) for sheet in baseline_sheets.values()],
    axis=1, ignore_index=True
)
female_all = pd.concat(
    [sheet.iloc[15:, C["col_female"]].reset_index(drop=True) for sheet in baseline_sheets.values()],
    axis=1, ignore_index=True
)

mean_dengue = data.mean(axis=1)
mean_female = female_all.mean(axis=1)
low_percentile = data.quantile(0.1, axis=1)
high_percentile = data.quantile(0.9, axis=1)

ticks = [C["year_start_week"] + C["weeks_per_year"] * i for i in range(C["total_years"] + 1)]
year_labels_pos = [(ticks[i] + ticks[i + 1]) / 2 for i in range(len(ticks) - 1)]
years = [str(i + 1) for i in range(C["total_years"])]


annual_data_list = []
for year in range(C["total_years"]):
    start = C["year_start_week"] + year * C["weeks_per_year"] - 1
    end = start + C["weeks_per_year"]
    year_sum = data.iloc[start:end, :].sum(axis=0)
    annual_data_list.append(year_sum)

df_annual = pd.DataFrame(annual_data_list).T
annual_mean = df_annual.mean(axis=0)
annual_std = df_annual.std(axis=0)
annual_low = df_annual.quantile(0.1, axis=0)
annual_high = df_annual.quantile(0.9, axis=0)
annual_sem = annual_std / np.sqrt(df_annual.shape[0])


def _save_and_show(filename):
    if C["save"]:
        plt.savefig(filename, dpi=C["dpi"])
        print(f"已保存: {filename}")
    if C["show"]:
        plt.show()


fig, (ax_week_l, ax_annual) = plt.subplots(
    2, 1, figsize=C["figsize_combined"], sharex=True, dpi=C["dpi"],
)
ax_week_r = ax_week_l.twinx()

line1, = ax_week_l.plot(
    mean_female, color=C["color_female"],
    linewidth=C["line_width"], label="Fertile Females",
)
ax_week_r.fill_between(
    mean_dengue.index, low_percentile, high_percentile,
    color=C["color_range_weekly"], alpha=C["range_alpha_weekly"],
    label="Max and Min Infections",
)
line2, = ax_week_r.plot(
    mean_dengue, color=C["color_native"],
    linewidth=C["line_width"], label="Average New Infections",
)

ax_week_l.set_ylabel("Fertile Females", fontsize=C["axis_label_size"], labelpad=15)
ax_week_l.set_ylim(*C["ylim_female"])
ax_week_l.tick_params(axis="y", labelsize=C["tick_label_size"])

ax_week_r.set_ylabel("Weekly New Infections", fontsize=C["axis_label_size"], labelpad=15)
ax_week_r.set_ylim(*C["ylim_cases"])
ax_week_r.tick_params(axis="y", labelsize=C["tick_label_size"])
ax_week_r.grid(True, axis="y", linestyle="--")

ax_week_l.set_title("Weekly New Infections", fontsize=C["title_size"], fontweight="bold", pad=15)
legend_elements_week = [
    line1,
    line2,
    Patch(facecolor=C["color_range_weekly"], alpha=C["range_alpha_weekly"], label="Max and Min Infections"),
]
ax_week_r.legend(handles=legend_elements_week, loc="upper right", fontsize=C["legend_size"])

x_centers = np.array(year_labels_pos)

ax_annual.fill_between(
    x_centers, annual_low.values, annual_high.values,
    color=C["color_range_annual"], alpha=C["range_alpha_annual"],
    label="10%-90% Infection Range",
)
ax_annual.plot(
    x_centers, annual_mean.values,
    color=C["color_native"], marker="o",
    linewidth=C["line_width"],
)
ax_annual.errorbar(
    x_centers, annual_mean.values, yerr=annual_sem.values,
    fmt="none", ecolor=C["color_native"],
    capsize=C["capsize"], elinewidth=C["elinewidth"],
    alpha=C["errorbar_alpha"],
)

ax_annual.set_ylabel("New Infections", fontsize=C["axis_label_size"], labelpad=15)
ax_annual.set_ylim(bottom=0)
ax_annual.tick_params(axis="y", labelsize=C["tick_label_size"])
ax_annual.set_title("Annual Dengue Infections", fontsize=C["title_size"], fontweight="bold", pad=15)
ax_annual.legend(loc="upper right", fontsize=C["legend_size"])
ax_annual.grid(True, axis="y", linestyle="--", alpha=C["grid_alpha"])

ax_annual.set_xlim(1, 1040)
ax_annual.set_xticks(ticks)
ax_annual.set_xticks(year_labels_pos, minor=True)
ax_annual.set_xticklabels([""] * len(ticks))
ax_annual.set_xticklabels(years, minor=True)
ax_annual.tick_params(axis="x", labelsize=18)
ax_annual.tick_params(axis="x", which="minor", labelsize=C["tick_label_size"])
ax_annual.set_xlabel("Year", fontsize=C["axis_label_size"], labelpad=15)

ax_week_l.tick_params(axis="x", labelsize=C["tick_label_size"], labelbottom=True)
ax_week_l.tick_params(axis="x", which="minor", labelsize=18, labelbottom=True)
ax_week_l.set_xlabel("Year", fontsize=C["axis_label_size"], labelpad=15)

for tick in ticks:
    ax_week_r.axvline(x=tick, linestyle="--", color=C["color_grid"], alpha=C["grid_alpha"])
    ax_annual.axvline(x=tick, linestyle="--", color=C["color_grid"], alpha=C["grid_alpha"])

fig.subplots_adjust(hspace=0.35)

ax_week_l.yaxis.set_label_coords(-0.12, 0.5)
ax_annual.yaxis.set_label_coords(-0.12, 0.5)

_save_and_show(os.path.join(SCRIPT_DIR, "Native_Infection_Combined." + C["format"]))


fig_h, (ax_week_left, ax_annual_right) = plt.subplots(
    1, 2, figsize=C["figsize_horizontal"], dpi=C["dpi"],
)
ax_week_right = ax_week_left.twinx()

line1_h, = ax_week_left.plot(
    mean_female, color=C["color_female"],
    linewidth=C["line_width"], label="Fertile Females",
)
ax_week_right.fill_between(
    mean_dengue.index, low_percentile, high_percentile,
    color=C["color_range_weekly"], alpha=C["range_alpha_weekly"],
    label="Max and Min Infections",
)
line2_h, = ax_week_right.plot(
    mean_dengue, color=C["color_native"],
    linewidth=C["line_width"], label="Average New Infections",
)

ax_week_left.set_ylabel("Fertile Females", fontsize=C["axis_label_size"], labelpad=15)
ax_week_left.set_ylim(*C["ylim_female"])
ax_week_left.tick_params(axis="y", labelsize=C["tick_label_size"])

ax_week_right.set_ylabel("Weekly New Infections", fontsize=C["axis_label_size"], labelpad=15)
ax_week_right.set_ylim(*C["ylim_cases"])
ax_week_right.tick_params(axis="y", labelsize=C["tick_label_size"])
ax_week_right.grid(True, axis="y", linestyle="--")

ax_week_left.set_title("Weekly New Infections", fontsize=C["title_size"], fontweight="bold", pad=15)
legend_elements_week_h = [
    line1_h,
    line2_h,
    Patch(facecolor=C["color_range_weekly"], alpha=C["range_alpha_weekly"], label="Max and Min Infections"),
]
ax_week_right.legend(handles=legend_elements_week_h, loc="upper right", fontsize=C["legend_size"])

ax_week_left.set_xlim(1, 1040)
ax_week_left.set_xticks(ticks)
ax_week_left.set_xticks(year_labels_pos, minor=True)
ax_week_left.set_xticklabels([""] * len(ticks))
ax_week_left.set_xticklabels(years, minor=True)
ax_week_left.tick_params(axis="x", labelsize=18)
ax_week_left.tick_params(axis="x", which="minor", labelsize=C["tick_label_size"])
ax_week_left.set_xlabel("Year", fontsize=C["axis_label_size"], labelpad=15)

for tick in ticks:
    ax_week_right.axvline(x=tick, linestyle="--", color=C["color_grid"], alpha=C["grid_alpha"])

x_centers_h = np.array(year_labels_pos)

ax_annual_right.fill_between(
    x_centers_h, annual_low.values, annual_high.values,
    color=C["color_range_annual"], alpha=C["range_alpha_annual"],
    label="10%-90% Infection Range",
)
ax_annual_right.plot(
    x_centers_h, annual_mean.values,
    color=C["color_native"], marker="o",
    linewidth=C["line_width"],
)
ax_annual_right.errorbar(
    x_centers_h, annual_mean.values, yerr=annual_sem.values,
    fmt="none", ecolor=C["color_native"],
    capsize=C["capsize"], elinewidth=C["elinewidth"],
    alpha=C["errorbar_alpha"],
)

ax_annual_right.set_ylabel("New Infections", fontsize=C["axis_label_size"], labelpad=15)
ax_annual_right.set_ylim(bottom=0)
ax_annual_right.tick_params(axis="y", labelsize=C["tick_label_size"])
ax_annual_right.set_title("Annual Dengue Infections", fontsize=C["title_size"], fontweight="bold", pad=15)
ax_annual_right.legend(loc="upper right", fontsize=C["legend_size"])
ax_annual_right.grid(True, axis="y", linestyle="--", alpha=C["grid_alpha"])

ax_annual_right.set_xlim(1, 1040)
ax_annual_right.set_xticks(ticks)
ax_annual_right.set_xticks(year_labels_pos, minor=True)
ax_annual_right.set_xticklabels([""] * len(ticks))
ax_annual_right.set_xticklabels(years, minor=True)
ax_annual_right.tick_params(axis="x", labelsize=18)
ax_annual_right.tick_params(axis="x", which="minor", labelsize=C["tick_label_size"])
ax_annual_right.set_xlabel("Year", fontsize=C["axis_label_size"], labelpad=15)

for tick in ticks:
    ax_annual_right.axvline(x=tick, linestyle="--", color=C["color_grid"], alpha=C["grid_alpha"])

fig_h.subplots_adjust(left=0.06, right=0.94, wspace=0.30)

_save_and_show(os.path.join(SCRIPT_DIR, "Native_Infection_Combined_Horizontal." + C["format"]))
