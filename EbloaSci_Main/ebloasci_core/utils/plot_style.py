"""Publication-oriented plotting helpers."""

from __future__ import annotations


SCI_COLORS = {
    "ink": "#1f2933",
    "primary": "#0f4c81",
    "secondary": "#c0392b",
    "accent": "#2e7d32",
    "gold": "#b8860b",
    "teal": "#007c89",
    "violet": "#6f5aa7",
    "muted": "#6c757d",
    "light": "#eef3f8",
    "grid": "#d7dde3",
}

MODEL_PALETTE = [
    "#0f4c81",
    "#c0392b",
    "#2e7d32",
    "#b8860b",
    "#007c89",
    "#6f5aa7",
    "#8c564b",
    "#4d4d4d",
]


def apply_sci_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": SCI_COLORS["ink"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": SCI_COLORS["ink"],
            "axes.labelsize": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "font.size": 10,
            "font.family": "DejaVu Sans",
            "legend.fontsize": 8.8,
            "legend.frameon": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "xtick.color": SCI_COLORS["ink"],
            "ytick.color": SCI_COLORS["ink"],
            "grid.color": SCI_COLORS["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.55,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "savefig.dpi": 450,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def polish_axes(ax, title: str | None = None, xlabel: str | None = None, ylabel: str | None = None) -> None:
    if title:
        ax.set_title(title)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylabel is not None:
        ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SCI_COLORS["ink"])
    ax.spines["bottom"].set_color(SCI_COLORS["ink"])


def format_time_axis(ax) -> None:
    import matplotlib.dates as mdates

    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def add_panel_label(ax, label: str) -> None:
    ax.text(
        0.01,
        0.98,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=SCI_COLORS["ink"],
    )


def save_figure(fig, save_path) -> str:
    from pathlib import Path

    target = Path(save_path)
    fig.savefig(target)
    if target.suffix.lower() == ".png":
        fig.savefig(target.with_suffix(".pdf"))
    return str(target)
