"""Headless Matplotlib exports for benchmark reports."""

from html import escape
from io import StringIO
from pathlib import Path

import numpy as np


def _axes(figure_size, title, xlabel, ylabel):
    # Avoid pyplot and leave the caller's interactive backend and open figures alone.
    from matplotlib.figure import Figure

    width, height = figure_size
    fig = Figure(figsize=(width / 100, height / 100), dpi=100, layout="constrained")
    ax = fig.subplots()
    ax.set(title=title or "", xlabel=xlabel or "", ylabel=ylabel or "")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-4, 5))
    return fig, ax


def _save_figure(fig, data, save_path, file_name, exts):
    folder = Path(save_path)
    folder.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        path = folder / f"{file_name}{ext}"
        if ext == ".html":
            buffer = StringIO()
            fig.savefig(buffer, format="svg")
            svg = buffer.getvalue()
            title = escape(str(file_name))
            path.write_text(
                f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
                "<style>body{font:16px system-ui;margin:2rem;color:#1e293b}svg{max-width:100%;height:auto}"
                "summary{cursor:pointer}th,td{padding:.3rem .6rem}</style>"
                f"<main>{svg[svg.index('<svg') :]}<details><summary>View data</summary>"
                f"{data.to_html(index=False, border=0, escape=True)}</details></main></html>",
                encoding="utf-8",
            )
        else:
            fig.savefig(path)


def export_boxplot_figures(
    df,
    figure_size=(500, 600),
    xlabel="Optimizer",
    ylabel=None,
    title="Boxplot of comparison models",
    show_legend=True,
    show_mean_only=False,
    exts=(".png", ".pdf"),
    file_name="boxplot",
    save_path="history",
):
    """Plot trial distributions grouped by optimizer. The diamond marks the mean.

    Unless show_mean_only is set, also draw a one-standard-deviation interval.
    HTML embeds an SVG and an expandable data table.
    """
    from matplotlib import colormaps

    column = df.columns[-1]
    fig, ax = _axes(figure_size, title, xlabel, column if ylabel is None else ylabel)
    groups = df.groupby("optimizer", sort=False)
    names = []
    for pos, (name, group) in enumerate(groups, 1):
        names.append(str(name))
        values = group[column].dropna().to_numpy(dtype=float)
        if not len(values):
            continue
        color = colormaps["tab10"]((pos - 1) % 10)
        artists = ax.boxplot(
            values,
            positions=[pos],
            widths=0.55,
            patch_artist=True,
            manage_ticks=False,
            boxprops={"facecolor": color, "alpha": 0.6},
            medianprops={"color": "#172554"},
        )
        artists["boxes"][0].set_label(str(name))
        ax.errorbar(
            pos,
            values.mean(),
            yerr=None if show_mean_only else values.std(),
            fmt="D",
            markersize=4,
            color="#0f172a",
            capsize=4,
        )
    ax.set_xticks(
        range(1, len(names) + 1),
        names,
        rotation=25 if len(names) > 3 or any(len(n) > 10 for n in names) else 0,
    )
    if show_legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize="small")
    _save_figure(fig, df, save_path, file_name, exts)


def export_convergence_figures(
    df,
    figure_size=(500, 600),
    xlabel="Epoch",
    ylabel="Fitness value",
    title="Convergence chart of comparison models",
    legend_name="Optimizer",
    exts=(".png", ".pdf"),
    file_name="convergence",
    save_path="history",
):
    """Draw one curve per optimizer, using one-based epochs and preserving early stops."""
    from matplotlib.ticker import MaxNLocator

    fig, ax = _axes(figure_size, title, xlabel, ylabel)
    epochs = np.arange(1, len(df) + 1)
    for name in df:
        series = df[name]
        ax.plot(epochs, series, label=str(name), marker="o" if series.count() == 1 else None)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(title=legend_name, frameon=False, fontsize="small")
    table = df.copy()
    table.insert(0, "Epoch", epochs, allow_duplicates=True)
    _save_figure(fig, table, save_path, file_name, exts)
