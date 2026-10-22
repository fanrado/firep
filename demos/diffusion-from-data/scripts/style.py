"""Shared plotting style for the diffusion note (same palette as the
wire-response-from-physics note)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MODEL = {"aligned": SERIES[0], "slices": SERIES[1], "full3d": SERIES[2], "garfield": SERIES[3]}
MODEL_LABEL = {"aligned": "aligned 2D", "slices": "phase slices", "full3d": "full 3D",
               "garfield": "Garfield (WCT)"}
MODELS = ["aligned", "slices", "full3d", "garfield"]
WIRE = {"u": "#eda100", "v": "#2a78d6", "w": "#eb6834"}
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
