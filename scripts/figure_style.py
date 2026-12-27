"""Shared look of the charts: one fixed colour and marker per predictor."""
COLOURS = {"constant_0.5": "#1f77e0", "empirical_mean": "#f97230", "beta_binomial": "#00b894"}
LABELS = {"constant_0.5": "constant 0.5", "empirical_mean": "empirical mean", "beta_binomial": "Beta-Binomial (ours)"}
MARKERS = {"constant_0.5": "^", "empirical_mean": "s", "beta_binomial": "o"}


def finish(figure, path, note):
    """Light grid, no box, a note about the data at the bottom, then save."""
    for axis in figure.axes:
        axis.grid(color="#e8e8e8", lw=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontsize(12)
    figure.text(0.01, 0.01, note, fontsize=8.5, color="#666666")
    figure.tight_layout(rect=(0, 0.045, 1, 1))
    figure.savefig(path, dpi=130, metadata={"Software": None})
