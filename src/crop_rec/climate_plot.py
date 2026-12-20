"""The rainfall-vs-temperature scatter chart of the web app (Matplotlib). Returns a Figure."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to memory; no pop-up window needed
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

# colours taken from the CropCast design
TEAL, TEAL_LIGHT, AMBER, AMBER_DARK, GREY_DOT = "#003A3E", "#0F5257", "#FEB63C", "#6E4900", "#9FAEAC"
PANEL, GRID, INK, INK_SOFT = "#E8F7F4", "#BFC8C9", "#111E1C", "#404849"


def climate_scatter(profile: pd.DataFrame, field: dict, top_crops: list[str], only_top: bool = False):
    """One dot per crop at its AVERAGE rainfall (x) and temperature (y); your field is the amber marker.

    profile    one row per crop, with columns 'rainfall' and 'temperature' (the crop averages)
    field      the values you typed: needs 'rainfall' and 'temperature'
    top_crops  the recommended crops, best first (drawn dark, with a name)
    only_top   True = draw only the recommended crops
    """
    others = profile.drop(index=[c for c in top_crops if c in profile.index])
    top = profile.loc[[c for c in top_crops if c in profile.index]]

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    fig.patch.set_facecolor(PANEL)
    ax.set_facecolor(PANEL)

    if not only_top and len(others):
        ax.scatter(others["rainfall"], others["temperature"], s=46, color=GREY_DOT, edgecolor="white",
                   linewidth=1.4, zorder=2)
    ax.scatter(top["rainfall"], top["temperature"], s=88, color=TEAL, edgecolor="white", linewidth=1.6, zorder=4)
    if len(top):                                               # a ring around the best crop
        best = top.iloc[0]
        ax.scatter([best["rainfall"]], [best["temperature"]], s=150, color=TEAL, edgecolor=AMBER,
                   linewidth=2.6, zorder=5)

    offsets = [(0, 13), (0, -19), (16, 8)]                     # keeps the three names apart
    for i, (crop, row) in enumerate(top.iterrows()):
        ax.annotate(crop.replace("_", " ").title(), (row["rainfall"], row["temperature"]),
                    xytext=offsets[i % 3], textcoords="offset points", ha="center",
                    fontsize=9.5, fontweight="bold", color=INK, zorder=6)

    xs = list(profile["rainfall"]) + [field["rainfall"]]
    ys = list(profile["temperature"]) + [field["temperature"]]
    x_low, x_high = min(xs), max(xs)
    y_low, y_high = min(ys), max(ys)
    x_pad, y_pad = max((x_high - x_low) * 0.06, 1), max((y_high - y_low) * 0.10, 1)
    ax.set_xlim(max(0, x_low - x_pad), x_high + x_pad)
    ax.set_ylim(y_low - y_pad, y_high + y_pad)

    ax.axvline(field["rainfall"], color="#CA8A04", linestyle=(0, (3, 3)), linewidth=1.3, zorder=3)
    ax.axhline(field["temperature"], color="#CA8A04", linestyle=(0, (3, 3)), linewidth=1.3, zorder=3)
    ax.scatter([field["rainfall"]], [field["temperature"]], s=120, color=AMBER, edgecolor=AMBER_DARK,
               linewidth=2, zorder=7)
    right_side = field["rainfall"] > ax.get_xlim()[0] + 0.7 * (ax.get_xlim()[1] - ax.get_xlim()[0])
    ax.annotate("Your field", (field["rainfall"], field["temperature"]), xytext=(-14 if right_side else 14, -20),
                textcoords="offset points", ha="right" if right_side else "left", fontsize=9.5,
                fontweight="bold", color=AMBER_DARK, zorder=8)

    ax.grid(color=GRID, linestyle=(0, (4, 4)), linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK_SOFT, labelsize=9, length=0)
    ax.set_xlabel("Average rainfall of the crop (mm)", color=INK, fontsize=10, fontweight="bold")
    ax.set_ylabel("Average temperature of the crop (\u00b0C)", color=INK, fontsize=10, fontweight="bold")

    handles = [Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=AMBER,
                      markeredgecolor=AMBER_DARK, label="Your field"),
               Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=TEAL,
                      markeredgecolor="white", label="Top 3 recommended")]
    if not only_top:
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=9, markerfacecolor=GREY_DOT,
                              markeredgecolor="white", label=f"Other crops in the data ({len(others)})"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=len(handles), frameon=False,
              fontsize=9, labelcolor=INK_SOFT, handletextpad=0.3, columnspacing=1.6)
    fig.tight_layout()
    return fig
