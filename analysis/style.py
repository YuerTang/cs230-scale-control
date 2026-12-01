"""Shared figure style: seaborn poster context with the project palette."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CLAY, OLIVE, RUST, OAT, INK = "#D97757", "#788C5D", "#B04A3A", "#C9BFA8", "#3D3929"
METHOD_COLOR = {"exact": OLIVE, "visual": CLAY, "none": OAT, "direct": RUST, "retrieval": INK}


def use():
    sns.set_theme(context="poster", style="ticks", font_scale=0.62,
                  rc={"axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
                      "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                      "savefig.dpi": 220, "savefig.bbox": "tight", "lines.linewidth": 2.2})
    return plt


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".png")
    fig.savefig(path_no_ext + ".pdf")
    plt.close(fig)
