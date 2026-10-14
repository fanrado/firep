"""Shared plotting style for the wire-response-from-physics note."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots in fixed order (validated default palette).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
# Fixed identities used throughout the note.
GEOM = {"aligned": SERIES[0], "slice": SERIES[1], "crossed": SERIES[2], "full3d": SERIES[3]}
GEOM_LABEL = {"aligned": "aligned 2D", "slice": "phase slices", "crossed": "crossed planes",
              "full3d": "full 3D"}
WIRE = {"g": "#6e6e6e", "u": "#eda100", "v": "#2a78d6", "w": "#eb6834"}
INK = "#333333"
MUTED = "#888888"
MESH = "#1baf7a"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
    "grid.color": "#e4e4e4", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "savefig.bbox": "tight",
})


def macro(name, value):
    return f"\\newcommand{{\\{name}}}{{{value}}}"


def sig(x, n=2):
    """A number to n significant figures, plain or with a power of ten."""
    import math
    if x == 0 or x != x:
        return "0" if x == 0 else "--"
    e = int(math.floor(math.log10(abs(x))))
    if round(abs(x) / 10 ** e, n - 1) >= 10:   # 9.97 -> 10 at n = 2
        e += 1
    if -3 <= e <= 3:
        return f"{x:.{max(n - 1 - e, 0)}f}"
    m = x / 10 ** e
    return f"\\ensuremath{{{m:.{n - 1}f}\\times10^{{{e}}}}}"


def nominor(ax):
    """No labels on the minor ticks of log axes (they collide)."""
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
