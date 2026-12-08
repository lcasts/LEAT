"""PDF export of the GUI plots with matplotlib, in the format of the LEAT figures of the dissertation
(160 mm wide, 16:9, 10 pt, sans-serif, open axes, light major grid, fixed colour per species)."""
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
TEXT_WIDTH = 160          # mm
RATIO = 16 / 9

STYLE = {
    "figure.figsize": (TEXT_WIDTH * MM, TEXT_WIDTH / RATIO * MM),
    "figure.constrained_layout.use": True,
    "savefig.bbox": "standard",
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "pdf.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["TeX Gyre Heros", "Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
}

# Tol YlOrBr, as the emission colour scale of the GUI
EMISSION_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "tol_ylorbr", ["#FFF7BC", "#FEC44F", "#FB9A29", "#CC4C02", "#662506"])


def _axes(ax):
    ax.grid(True, which="major", linewidth=0.4, alpha=0.35)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _c(color):
    """Light line colour of the dark GUI theme back to black for print."""
    return "black" if str(color).upper() == "#FAFAFA" else color


def _pdf(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


LINE_STYLES = ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2))]


def lines_pdf(series, xlabel, ylabel, xlog=False, ylog=False):
    """series: list of dict(x, y, label, color, optional linestyle_index)."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        for s in series:
            ax.plot(s["x"], s["y"], color=_c(s["color"]), label=s["label"],
                    linestyle=LINE_STYLES[s.get("linestyle_index", 0) % len(LINE_STYLES)])
        if xlog:
            ax.set_xscale("log")
        if ylog:
            ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _axes(ax)
        if len(series) > 1:
            ax.legend(frameon=False, ncol=2 if len(series) > 6 else 1)
        return _pdf(fig)


def stairs_pdf(edges, series, xlabel, ylabel, log=False, horizontal=False, legend_outside=False):
    """Binned distributions as stairs. series: list of dict(values, label, color, linestyle_index);
    horizontal: bins on the y axis."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        for s in series:
            v = np.asarray(s["values"], float)
            if log:
                v = np.where(v > 1e-6 * np.nanmax(v), v, np.nan)
            ax.stairs(v, edges, orientation="horizontal" if horizontal else "vertical", baseline=None, linewidth=1.2,
                      color=_c(s["color"]), linestyle=LINE_STYLES[s.get("linestyle_index", 0) % len(LINE_STYLES)],
                      label=s["label"])
        if log:
            (ax.set_xscale if horizontal else ax.set_yscale)("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _axes(ax)
        if legend_outside:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
        else:
            ax.legend(frameon=False, ncol=2 if len(series) > 6 else 1)
        return _pdf(fig)


def ground_track_pdf(coastlines, lon, lat, values, label, pad, xlabel="Longitude / °", ylabel="Latitude / °"):
    """Ground track with the emission per row (log10) and coastlines."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots()
        for line in coastlines:
            arr = np.asarray(line)
            ax.plot(arr[:, 0], arr[:, 1], color="0.6", linewidth=0.5, zorder=1)
        c = np.log10(values)
        sc = ax.scatter(lon, lat, c=c, cmap=EMISSION_CMAP, vmin=max(c.min(), c.max() - 6), vmax=c.max(),
                        s=8, linewidths=0, zorder=2)
        fig.colorbar(sc, ax=ax, label=label)
        ax.set_xlim(np.min(lon) - pad, np.max(lon) + pad)
        ax.set_ylim(np.min(lat) - pad, np.max(lat) + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        _axes(ax)
        return _pdf(fig)
