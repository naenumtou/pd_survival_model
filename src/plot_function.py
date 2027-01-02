import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from src.tlge import tlge_sf

# Chart colors
COLOR_KM = "#257de0"
COLOR_FIT = "#f47230"
COLOR_TEXT = "#666666"
COLOR_GRID = "#e5e5e5"
COLOR_ALERT = "#dc3c3d"
COLOR_RAMP = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]


def panel_grid(
    n_panel: int
) -> dict:

    """
    Create a grid of panels, four per row, and hide the unused ones.

    Description:
        Panels share the horizontal axis. The lowest visible panel of each
        column keeps its tick labels.

    Args:
        n_panel (int)   : Number of panels needed.

    Returns:
        dict: {
            fig (Figure)    : figure,
            axes (list)     : used panels in reading order
        }
    """

    n_row = int(np.ceil(n_panel / 4))
    fig, axes = plt.subplots(n_row, 4, figsize = (16, 3.4 * n_row), sharex = True, squeeze = False)
    for i, ax in enumerate(axes.flat):
        ax.set_visible(i < n_panel)
        ax.tick_params(labelbottom = i < n_panel <= i + 4)

    return {
        "fig": fig,
        "axes": list(axes.flat)[:n_panel]
    }


def panel_finish(
    fig: Figure,
    axes: list,
    x_label: str,
    y_label: str
) -> Figure:

    """
    Apply the common style, axis labels and legend to a grid of panels.

    Description:
        The legend collects every distinct label across panels.

    Args:
        fig (Figure)    : Figure from panel_grid().
        axes (list)     : Used panels from panel_grid().
        x_label (str)   : Label of the horizontal axis.
        y_label (str)   : Label of the vertical axis.

    Returns:
        Figure: Finished figure.
    """

    legend = {}
    for i, ax in enumerate(axes):
        ax.grid(color = COLOR_GRID, linewidth = 0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors = COLOR_TEXT, labelsize = 9)
        if i + 4 >= len(axes):
            ax.set_xlabel(x_label, color = COLOR_TEXT)
        if i % 4 == 0:
            ax.set_ylabel(y_label, color = COLOR_TEXT)
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))

    fig.legend(list(legend.values()), list(legend), loc = "upper center", ncol = len(legend), frameon = False)
    fig.tight_layout(rect = (0, 0, 1, 0.96))
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_km_tlge(
    km: pd.DataFrame,
    params: pd.DataFrame,
    horizon: int
) -> Figure:

    """
    Plot Kaplan-Meier against the fitted TL-GE curve, one panel per segment.

    Description:
        Kaplan-Meier is a step curve over the observed months. TL-GE is drawn
        up to the horizon, and the dotted line marks the last observed month.
        Each panel has its own vertical scale.

    Args:
        km (pd.DataFrame)       : km_by_segment() output.
        params (pd.DataFrame)   : tlge_by_segment() output.
        horizon (int)           : Lifetime horizon in months.

    Returns:
        Figure: Grid of panels, four per row.
    """

    grid = panel_grid(n_panel = len(params))
    fig, axes = grid["fig"], grid["axes"]
    t = np.arange(0, horizon + 1)

    for ax, (segment, fit) in zip(axes, params.iterrows()):
        sf_km = km.loc[segment, "sf_km"]
        ax.step(
            np.r_[0, sf_km.index],
            np.r_[1, sf_km],
            where = "post",
            color = COLOR_KM,
            linewidth = 2,
            label = "Kaplan-Meier"
        )
        ax.plot(
            t,
            tlge_sf(t = t, c = fit["c"], lam = fit["lam"]),
            color = COLOR_FIT,
            linewidth = 2,
            label = "TL-GE"
        )
        ax.axvline(fit["k_obs"], color = COLOR_TEXT, linewidth = 1, linestyle = ":", label = "Last observed month")
        ax.set_title(segment, fontsize = 11, loc = "left")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1))
        ax.set_xticks(range(0, horizon + 1, 24))

    return panel_finish(
        fig = fig,
        axes = axes,
        x_label = "Months after observation (k)",
        y_label = "Survival S(k)"
    )


def plot_term(
    term: pd.DataFrame,
    rank_groups: list,
    column: str,
    y_label: str,
    log_scale: bool = False
) -> Figure:

    """
    Plot one column of the PD term structure, one line per segment.

    Description:
        One panel per rank group. Lines go from light to dark in segment
        order, so a darker line is expected to lie above a lighter one.

    Args:
        term (pd.DataFrame)     : term_structure() output.
        rank_groups (list)      : Lists of segments in risk order.
        column (str)            : Column to plot.
        y_label (str)           : Label of the vertical axis.
        log_scale (bool)        : Use a log vertical axis (Default: False).

    Returns:
        Figure: One panel per rank group.
    """

    fig, axes = plt.subplots(1, len(rank_groups), figsize = (16, 4.6), squeeze = False)

    for ax, group in zip(axes.flat, rank_groups):
        steps = np.linspace(0, len(COLOR_RAMP) - 1, len(group)).round().astype(int)
        for segment, step in zip(group, steps):
            line = term[term["segment"] == segment]
            ax.plot(line["k"], line[column], color = COLOR_RAMP[step], linewidth = 2, label = segment)
        if log_scale:
            ax.set_yscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = None if not log_scale else 3))
        ax.set_xticks(range(0, int(term["k"].max()) + 1, 24))
        ax.set_xlabel("Months after observation (k)", color = COLOR_TEXT)
        ax.grid(color = COLOR_GRID, linewidth = 0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors = COLOR_TEXT, labelsize = 9)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles[::-1],
            labels[::-1],
            loc = "center left",
            bbox_to_anchor = (1, 0.5),
            frameon = False
        )

    axes[0, 0].set_ylabel(y_label, color = COLOR_TEXT)
    fig.tight_layout()
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_curve_band(
    curve: pd.DataFrame,
    segments: list
) -> Figure:

    """
    Plot the bootstrap band of Kaplan-Meier with the TL-GE curve.

    Description:
        Months where TL-GE lies outside the band are marked.

    Args:
        curve (pd.DataFrame)    : "curve" table from test_curve_fit().
        segments (list)         : Segment labels in display order.

    Returns:
        Figure: Grid of panels, four per row.
    """

    grid = panel_grid(n_panel = len(segments))

    for ax, segment in zip(grid["axes"], segments):
        line = curve[curve["segment"] == segment]
        outside = line[~line["inside"]]
        ax.fill_between(line["k"], line["lower"], line["upper"], color = COLOR_KM, alpha = 0.2, linewidth = 0, label = "95% bootstrap band")
        ax.plot(line["k"], line["sf_km"], color = COLOR_KM, linewidth = 2, label = "Kaplan-Meier")
        ax.plot(line["k"], line["sf"], color = COLOR_FIT, linewidth = 2, label = "TL-GE")
        ax.scatter(outside["k"], outside["sf"], color = COLOR_ALERT, marker = "x", s = 28, linewidth = 1.5, zorder = 3, label = "TL-GE outside band")
        ax.set_title(f"{segment}: {line['inside'].mean():.0%} of months inside", fontsize = 11, loc = "left")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1))

    return panel_finish(
        fig = grid["fig"],
        axes = grid["axes"],
        x_label = "Months after observation (k)",
        y_label = "Survival S(k)"
    )


def plot_ae_year(
    ae_year: pd.DataFrame,
    segments: list
) -> Figure:

    """
    Plot the yearly actual over expected ratio per segment.

    Description:
        The horizontal line at 1 marks actual defaults equal to expected.

    Args:
        ae_year (pd.DataFrame)  : "ae_year" table from test_ae().
        segments (list)         : Segment labels in display order.

    Returns:
        Figure: Grid of panels, four per row.
    """

    grid = panel_grid(n_panel = len(segments))

    for ax, segment in zip(grid["axes"], segments):
        line = ae_year[ae_year["segment"] == segment]
        ax.axhline(1, color = COLOR_TEXT, linewidth = 1, linestyle = "--", label = "Actual = expected")
        ax.plot(line["year"], line["ae"], color = COLOR_KM, linewidth = 2, marker = "o", markersize = 6, label = "A/E")
        ax.set_title(segment, fontsize = 11, loc = "left")
        ax.set_ylim(bottom = 0)
        ax.set_xticks(sorted(ae_year["year"].unique()))

    return panel_finish(
        fig = grid["fig"],
        axes = grid["axes"],
        x_label = "Calendar year",
        y_label = "Actual / expected"
    )


def plot_stability(
    windows: pd.DataFrame,
    segments: list,
    green: float,
    amber: float
) -> Figure:

    """
    Plot the relative PD change of each rolling window against the full sample.

    Description:
        The shaded area is the green zone and the dashed lines are the amber
        limit. A point beyond the dashed lines turns the segment red. All
        panels share one vertical scale.

    Args:
        windows (pd.DataFrame)  : "windows" table from test_stability().
        segments (list)         : Segment labels in display order.
        green (float)           : Green threshold of the absolute change.
        amber (float)           : Amber threshold of the absolute change.

    Returns:
        Figure: Grid of panels, four per row.
    """

    grid = panel_grid(n_panel = len(segments))
    limit = 1.1 * max(amber, windows[["change_12m", "change_lifetime"]].abs().to_numpy().max())

    for ax, segment in zip(grid["axes"], segments):
        line = windows[windows["segment"] == segment]
        x = np.arange(len(line))
        ax.axhspan(-green, green, color = COLOR_GRID, alpha = 0.6, linewidth = 0, label = f"Green zone (within {green:.0%})")
        ax.axhline(amber, color = COLOR_ALERT, linewidth = 1, linestyle = "--", label = f"Red limit ({amber:.0%})")
        ax.axhline(-amber, color = COLOR_ALERT, linewidth = 1, linestyle = "--")
        ax.axhline(0, color = COLOR_TEXT, linewidth = 1)
        ax.plot(x, line["change_12m"], color = COLOR_KM, linewidth = 2, marker = "o", markersize = 7, label = "12-month PD")
        ax.plot(x, line["change_lifetime"], color = COLOR_FIT, linewidth = 2, marker = "s", markersize = 6, label = "Lifetime PD")
        ax.set_title(segment, fontsize = 11, loc = "left")
        ax.set_ylim(-limit, limit)
        ax.set_xlim(-0.3, len(line) - 0.7)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = 0))
        ax.set_xticks(x, [w.replace(" to ", "\nto ") for w in line["window"]])

    return panel_finish(
        fig = grid["fig"],
        axes = grid["axes"],
        x_label = "Snapshot window",
        y_label = "Change vs full sample"
    )


def plot_dep_var(
    monthly: pd.DataFrame
) -> Figure:

    """
    Plot the dependent variable of the forward-looking model.

    Description:
        Same chart as plot_dep_var() in pd_cohort_model. The target is the
        actual over expected ratio (left axis). The observed monthly default
        rate is shown for reference (right axis).

    Args:
        monthly (pd.DataFrame)  : monthly_default() output.

    Returns:
        Figure: One panel with two vertical axes.
    """

    fig, ax = plt.subplots(figsize = (10, 6))
    fig.suptitle("Historical dependent variable")
    ax.plot(monthly.index, monthly["ae"], color = "#ffd500", linewidth = 2, label = "Actual / expected")
    ax.set_ylabel("Actual / expected")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}"))

    ax_r = ax.twinx()
    ax_r.plot(
        monthly.index, monthly["actual"] / monthly["n_at_risk"],
        color = "#808080", linestyle = "--", linewidth = 2, label = "Monthly default rate"
    )
    ax_r.set_ylabel("Monthly default rate")
    ax_r.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = 2))

    lines, labels = ax.get_legend_handles_labels()
    lines_r, labels_r = ax_r.get_legend_handles_labels()
    ax.legend(lines + lines_r, labels + labels_r, loc = "upper right")
    fig.tight_layout()
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_univariate(
    univariate: pd.DataFrame,
    alpha: float
) -> Figure:

    """
    Plot the univariate result of every MEV.

    Description:
        Same chart as plot_univariate() in pd_cohort_model, with the
        corrected p-value (q_value) on the horizontal axis and the explained
        share of deviance instead of R-Square. There is no threshold on the
        explained share. MEVs that are significant with the expected sign but
        fail the trend check have their own category.

    Args:
        univariate (pd.DataFrame)   : univariate_selection() output.
        alpha (float)               : Significance level after correction.

    Returns:
        Figure: One point per MEV.
    """

    significant = univariate["q_value"] < alpha
    categories = {
        "Not significant": (~significant, "#95a5a6"),
        "Wrong sign": (significant & ~univariate["sign_ok"], "#e74c3c"),
        "Fails trend check": (significant & univariate["sign_ok"] & ~univariate["trend_ok"], "#f39c12"),
        "Pass": (univariate["pass"], "#2ecc71")
    }
    neg_log_q = -np.log10(univariate["q_value"].clip(lower = 1e-300))

    fig, ax = plt.subplots(figsize = (10, 6))
    for label, (mask, color) in categories.items():
        ax.scatter(
            neg_log_q[mask], univariate.loc[mask, "explained"],
            c = color, label = f"{label} ({mask.sum()})",
            alpha = 1.0 if label == "Pass" else 0.6,
            s = 30 if label == "Pass" else 18,
            linewidths = 1
        )
    ax.axvline(-np.log10(alpha), color = "red", linewidth = 0.8, linestyle = "--", alpha = 0.6, label = f"q = {alpha}")
    ax.set_xlabel("-log10(q-value)")
    ax.set_ylabel("Explained deviance")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = 0))
    ax.set_title("Univariate analysis\n(q-value, explained deviance, sign and trend check)")
    ax.legend(frameon = True, facecolor = "white", loc = "lower right")
    fig.tight_layout()
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_cluster_timeseries(
    x: pd.DataFrame,
    clusters: pd.DataFrame
) -> Figure:

    """
    Plot the MEVs of each cluster over the modelling months.

    Description:
        Same chart as plot_cluster_timeseries() in pd_cohort_model. Gray
        lines are all MEVs of the cluster, colored lines are the selected
        ones.

    Args:
        x (pd.DataFrame)            : Standardised MEVs.
        clusters (pd.DataFrame)     : cluster_selection() output.

    Returns:
        Figure: One panel per cluster, three per row.
    """

    groups = clusters.groupby("cluster")
    n_row = int(np.ceil(groups.ngroups / 3))
    fig, axes = plt.subplots(n_row, 3, figsize = (20, 8 / 3 * n_row), sharex = True, sharey = True, squeeze = False, layout = "constrained")
    fig.suptitle("Multivariate analysis\n(Variables clustering)")

    for ax, (cluster, group) in zip(axes.flat, groups):
        ax.plot(x.index, x[group.index], color = "#808080", alpha = 0.5, linewidth = 0.5)
        ax.plot(x.index, x[group.index[group["selected"]]], linewidth = 2)
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
        ax.set_title(f"Cluster - {cluster} ({len(group)} MEVs, {group["selected"].sum()} selected)")
    for ax in axes.flat[groups.ngroups:]:
        ax.set_visible(False)

    fig.supylabel("Z-Score")
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_out_of_time(
    monthly: pd.DataFrame,
    table: pd.DataFrame,
    multiplier: pd.DataFrame,
    folds: pd.DataFrame
) -> Figure:

    """
    Plot monthly A/E against the multiplier predicted for later months.

    Description:
        Every prediction comes from a fit on the months before its test
        window. Dotted lines mark the start of each test window.

    Args:
        monthly (pd.DataFrame)      : monthly_default() output.
        table (pd.DataFrame)        : Rows of the out_of_time_test() table to plot.
        multiplier (pd.DataFrame)   : Predicted multiplier, test months x models.
        folds (pd.DataFrame)        : Test windows.

    Returns:
        Figure: One panel per model.
    """

    fig, axes = plt.subplots(len(table), 1, figsize = (14, 4 * len(table)), sharex = True, squeeze = False)
    for ax, (name, members) in zip(axes.flat, table["members"].items()):
        ax.axhline(1, color = COLOR_TEXT, linewidth = 1, linestyle = "--", label = "TTC baseline")
        ax.plot(monthly.index, monthly["ae"], color = COLOR_KM, linewidth = 1.5, marker = "o", markersize = 4, label = "Actual / expected")
        for i, fold in enumerate(folds.itertuples()):
            part = multiplier.loc[fold.test_start:fold.test_end, name]
            ax.plot(part.index, part, color = COLOR_FIT, linewidth = 2, label = "Predicted multiplier" if i == 0 else None)
            ax.axvline(fold.test_start, color = COLOR_TEXT, linewidth = 1, linestyle = ":")
        ax.set_title(f"{name}: {members}", fontsize = 11, loc = "left")
        ax.set_ylabel("Multiplier", color = COLOR_TEXT)
        ax.grid(color = COLOR_GRID, linewidth = 0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors = COLOR_TEXT, labelsize = 9)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "upper right", ncol = 3, frameon = False)
    fig.tight_layout(rect = (0, 0, 1, 0.94))
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig


def plot_backtest(
    backtest: pd.DataFrame,
    model_name: str
) -> Figure:

    """
    Plot the actual against the predicted monthly default rate.

    Description:
        Both rates are defaults over accounts at risk in the calendar month.

    Args:
        backtest (pd.DataFrame)     : backtest_model() output.
        model_name (str)            : Model name for the title.

    Returns:
        Figure: One panel.
    """

    rate = backtest[["actual", "predicted"]].div(backtest["n_at_risk"], axis = 0)

    fig, ax = plt.subplots(figsize = (10, 6))
    fig.suptitle(f"Back-testing: {model_name}")
    ax.plot(rate.index, rate["actual"], color = "#ffd500", linewidth = 2, label = "Actual")
    ax.plot(rate.index, rate["predicted"], color = "#808080", linewidth = 2, label = "Predicted")
    ax.set_ylabel("Monthly default rate")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax = 1, decimals = 2))
    ax.legend(frameon = True, facecolor = "white", loc = "upper right")
    fig.tight_layout()
    plt.close(fig) #Returned figure is displayed once by the notebook

    return fig
