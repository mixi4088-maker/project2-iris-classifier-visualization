"""Visualization tasks for Project 2 (Iris classifier visualization).

All functions only draw: model fitting and data splitting stay in ``main.py``.
The palette follows the lecture slides so the figures read as one coherent set:

* setosa     -> pastel blue   / deep blue marker
* versicolor -> pastel orange / deep orange marker
* virginica  -> pastel mint   / deep teal marker

Coordinates and units
---------------------
2D views : x_3 = petal length (cm), x_4 = petal width (cm), standardized before fitting.
3D views : x_2 = sepal width (cm), x_3 = petal length (cm), x_4 = petal width (cm),
           fitted in raw centimetre units by the supplied binary model.
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# Shared visual constants (lecture palette)
# ---------------------------------------------------------------------------
PASTEL = ("#BBD5F0", "#F9CFB4", "#B6E0D2")   # predicted class regions
POINT_COLORS = ("#2B6CB0", "#D96B27", "#1F8A6B")  # measured flowers
INK = "#233238"
GRID_COLOR = "#D9E1E3"
PROB_CMAP = "viridis"

# Species names in the order used by sklearn's Iris target encoding.
SPECIES = ("setosa", "versicolor", "virginica")


def _style_2d(ax, x_lim=(0.6, 7.3), y_lim=(-0.1, 2.8)):
    """Apply the same axes, units, ticks and frame to every 2D panel."""
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)
    ax.set_xlabel(r"$x_3$ · Petal length (cm)", fontsize=10)
    ax.set_ylabel(r"$x_4$ · Petal width (cm)", fontsize=10)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7])
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=9)


def _mark_probe_a(ax):
    """Highlight the lecture's reference probe A = (5.0, 1.2) cm."""
    ax.scatter([5.0], [1.2], s=70, facecolors="none",
               edgecolors=INK, linewidths=1.4, zorder=6)
    ax.annotate("A", (5.0, 1.2), xytext=(11, 11), textcoords="offset points",
                fontsize=9, fontweight="bold", color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=INK, lw=0.6),
                zorder=7)


def _legend_2d(ax, outlined=False):
    """Species legend; ``outlined`` draws hollow markers for probability maps."""
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor="none" if outlined else POINT_COLORS[k],
               markeredgecolor=POINT_COLORS[k], markeredgewidth=1.4,
               label=SPECIES[k])
        for k in range(3)
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92,
              facecolor="white", edgecolor=GRID_COLOR, fontsize=8.5,
              handletextpad=0.3, borderpad=0.5)


# ---------------------------------------------------------------------------
# Task #1, slides 43-46 — 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Draw the predicted species regions behind the measured Iris flowers.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Destination axes (2D, petal length vs petal width in cm).
    xx, yy : ndarray, shape (120, 160)
        Meshgrid of standardized probe coordinates (returned in cm for display).
    region : ndarray, shape (120, 160)
        Predicted class ID at each probe (0=setosa, 1=versicolor, 2=virginica).
    X, y : ndarray
        Observed petal measurements (cm) and their true species IDs.

    Notes
    -----
    Discrete ``contourf`` levels at -0.5, 0.5, 1.5, 2.5 put each integer label
    in one flat pastel tile; ``contour`` at 0.5 / 1.5 traces the decision edges.
    """
    # One discrete color band per integer class label.
    levels = np.array([-0.5, 0.5, 1.5, 2.5])
    ax.contourf(xx, yy, region, levels=levels, colors=PASTEL,
                antialiased=True, zorder=1)
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors=INK,
               linewidths=1.3, zorder=2)

    # Overlay measured flowers so disagreements with the background are visible.
    colors = np.asarray(POINT_COLORS)[np.asarray(y, dtype=int)]
    ax.scatter(X[:, 0], X[:, 1], c=colors, s=26, edgecolors="white",
               linewidths=0.55, alpha=0.95, zorder=4)

    _style_2d(ax)
    _mark_probe_a(ax)
    _legend_2d(ax)
    ax.set_title("Predicted regions & measured flowers", fontsize=11,
                 fontweight="bold", color=INK, pad=9)


# ---------------------------------------------------------------------------
# Task #1, slides 47-49 — probability maps for each classifier
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one 0-1 probability map per species with a shared color scale.

    ``probabilities[..., k]`` is P(class_names[k] | x_3, x_4); column order is
    taken from ``model.classes_`` by ``main.py`` (0, 1, 2 for the 2D models).
    """
    axes = np.asarray(axes).ravel()
    levels = np.linspace(0.0, 1.0, 21)  # identical levels for all three panels

    for k, ax in enumerate(axes[:len(class_names)]):
        im = ax.contourf(xx, yy, probabilities[..., k], levels=levels,
                         cmap=PROB_CMAP, vmin=0.0, vmax=1.0, zorder=1)
        # The 0.5 contour is exactly the pair of decision boundaries.
        ax.contour(xx, yy, probabilities[..., k], levels=[0.5],
                   colors="white", linewidths=1.0, linestyles="--", zorder=2)

        _style_2d(ax)
        _mark_probe_a(ax)

        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                                  ticks=[0.0, 0.5, 1.0])
        cbar.set_label(rf"$P(\mathrm{{{class_names[k]}}})$", fontsize=9)
        cbar.ax.tick_params(labelsize=8)
        ax.set_title(rf"$P(\mathrm{{{class_names[k]}}})$", fontsize=11,
                     fontweight="bold", color=INK, pad=9)

    # A compact note identifies the shared reference probe A.
    axes[0].text(0.02, 0.04, "Probe A = (5.0, 1.2) cm",
                 transform=axes[0].transAxes, fontsize=8, color=INK,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRID_COLOR))


# ---------------------------------------------------------------------------
# Task #2, slides 50-52 — binary decision plane in 3D
# ---------------------------------------------------------------------------
def _style_3d(ax, X):
    """Label x_2, x_3, x_4 (cm) and set a balanced 3D box."""
    ax.set_xlabel(r"$x_2$ · Sepal width (cm)", fontsize=9, labelpad=8)
    ax.set_ylabel(r"$x_3$ · Petal length (cm)", fontsize=9, labelpad=8)
    ax.set_zlabel(r"$x_4$ · Petal width (cm)", fontsize=9, labelpad=6)
    ax.set_xlim(1.9, 3.7)
    ax.set_ylim(2.8, 7.2)
    ax.set_zlim(0.6, 2.8)
    ax.set_xticks([2.0, 2.5, 3.0, 3.5])
    ax.set_yticks([3.0, 4.0, 5.0, 6.0, 7.0])
    ax.set_zticks([0.75, 1.25, 1.75, 2.25, 2.75])
    ax.set_box_aspect((1.8, 4.4, 2.2))
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=8)
    ax.grid(True, color=GRID_COLOR, linewidth=0.6)
    ax.set_title("Binary logistic boundary in 3D", fontsize=11,
                 fontweight="bold", color=INK, pad=10)


def plot_boundary_3d(ax, model, X, y):
    """Draw the 100 observed non-setosa flowers and the plane P(virginica)=0.5.

    For a linear binary logistic model, ``s = w2*x2 + w3*x3 + w4*x4 + b`` and
    ``q = sigmoid(s) = P(virginica)``.  Setting ``q = 0.5`` is equivalent to
    ``s = 0``, so solving for ``x4`` on an ``(x2, x3)`` grid gives a plane.
    The supplied ``model3`` was fitted on raw centimetres, so no scaling here.
    """
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]

    # Solve w2*x2 + w3*x3 + w4*x4 + b = 0 for x4 at each grid vertex.
    x2_grid, x3_grid = np.meshgrid(np.linspace(2.0, 3.6, 12),
                                   np.linspace(3.0, 7.0, 16))
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    ax.plot_surface(x2_grid, x3_grid, x4_grid, color="#8AA6A0", alpha=0.38,
                    edgecolor="#5E7A75", linewidth=0.25, shade=True, zorder=1)

    # Observed versicolor (class 1) and virginica (class 2) flowers.
    # Reuse the same species colors as the 2D views: orange / teal.
    # classes_ = [1, 2] -> searchsorted gives 0 (versicolor), 1 (virginica)
    idx = np.searchsorted(model.classes_, np.asarray(y, dtype=int))
    colors = np.asarray(POINT_COLORS[1:])[idx]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors, s=34,
               edgecolors="white", linewidths=0.5, depthshade=False, zorder=4)

    _style_3d(ax, X)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor=POINT_COLORS[1], markeredgecolor="white",
               label="versicolor"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor=POINT_COLORS[2], markeredgecolor="white",
               label="virginica"),
        Patch(facecolor="#8AA6A0", edgecolor="#5E7A75", alpha=0.38,
              label=r"$q=P(\mathrm{virginica})=0.5$"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True,
              framealpha=0.92, facecolor="white", edgecolor=GRID_COLOR)


# ---------------------------------------------------------------------------
# Task #3, slide 53 — probabilities throughout the 3D feature space
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Color a 3D lattice of synthetic probes by q = P(virginica).

    ``model.classes_`` is ``[1, 2]`` -> ``[versicolor, virginica]``, so the
    virginica probability is column 1 (not column 2 as in the 3-class model).
    """
    # 11 x 15 x 11 = 1815 synthetic probes spanning the observed 3D cloud.
    x2_vals = np.linspace(2.0, 3.6, 11)
    x3_vals = np.linspace(3.0, 7.0, 15)
    x4_vals = np.linspace(0.8, 2.6, 11)
    g2, g3, g4 = np.meshgrid(x2_vals, x3_vals, x4_vals, indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]

    p = model.predict_proba(probes)
    virg_col = list(model.classes_).index(2)  # virginica is class ID 2
    q = p[:, virg_col]

    im = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2],
                    c=q, cmap=PROB_CMAP, vmin=0.0, vmax=1.0,
                    s=22, marker="o", alpha=0.65, linewidths=0,
                    depthshade=False, zorder=1)

    # Outlined circles mark measured flowers, keeping observations distinguishable.
    # classes_ = [1, 2] -> searchsorted gives 0 (versicolor), 1 (virginica)
    idx = np.searchsorted(model.classes_, np.asarray(y, dtype=int))
    edge_colors = np.asarray(POINT_COLORS[1:])[idx]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=58, facecolors="none",
               edgecolors=edge_colors, linewidths=1.4,
               depthshade=False, zorder=4)

    _style_3d(ax, X)
    ax.set_title(r"3D probability $q=P(\mathrm{virginica})$", fontsize=11,
                 fontweight="bold", color=INK, pad=10)
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor="none", markeredgecolor=POINT_COLORS[1],
               markeredgewidth=1.4, label="versicolor"),
        Line2D([0], [0], marker="o", linestyle="none", markersize=6,
               markerfacecolor="none", markeredgecolor=POINT_COLORS[2],
               markeredgewidth=1.4, label="virginica"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True,
              framealpha=0.92, facecolor="white", edgecolor=GRID_COLOR)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                              ticks=[0.0, 0.5, 1.0])
    cbar.set_label(r"$q=P(\mathrm{virginica}\,|\,x_2,x_3,x_4)$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)


# ---------------------------------------------------------------------------
# Task #4, slides 54-57 — optional hook for a saved-state replay
# ---------------------------------------------------------------------------
def draw_frame(ax, state, grid, shape, X, y):
    """Draw decision regions produced by one saved parameter state (W, b).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Destination 2D axes.
    state : dict or tuple
        ``{"W": (2, 3), "b": (3,), "epoch": int, "scaler": StandardScaler}``
        or a plain ``(W, b)`` pair. ``W`` and ``b`` act on standardized probes.
    grid : ndarray, shape (N, 2)
        Standardized petal probes ``[x_3, x_4]`` (rows of the meshgrid).
    shape : tuple
        Original 2D meshgrid shape so flat predictions can be reshaped.
    X : ndarray, shape (N, 2)
        Observed petal measurements in centimetres (raw units).
    y : ndarray, shape (N,)
        True species IDs, used only to color the observed flowers.

    Notes
    -----
    Softmax is monotonic, so ``argmax(grid @ W + b)`` gives the predicted class
    without explicitly computing probabilities. The optional ``scaler`` maps
    the synthetic probes back to centimetres for display alongside ``X``.
    """
    if isinstance(state, dict):
        W, b = state["W"], state["b"]
        epoch = state.get("epoch")
        scaler = state.get("scaler")
    else:
        W, b = state
        epoch, scaler = None, None

    # Predicted species at every synthetic probe, reshaped onto the meshgrid.
    logits = grid @ W + b
    region = logits.argmax(axis=1).reshape(shape)

    # Display coordinates: inverse-transform probes to cm when a scaler is given.
    display = scaler.inverse_transform(grid) if scaler is not None else grid
    gx, gy = display[:, 0].reshape(shape), display[:, 1].reshape(shape)

    levels = np.array([-0.5, 0.5, 1.5, 2.5])
    ax.contourf(gx, gy, region, levels=levels, colors=PASTEL,
                antialiased=True, zorder=1)
    ax.contour(gx, gy, region, levels=[0.5, 1.5], colors=INK,
               linewidths=1.2, zorder=2)
    ax.scatter(X[:, 0], X[:, 1],
               c=np.asarray(POINT_COLORS)[np.asarray(y, dtype=int)],
               s=22, edgecolors="white", linewidths=0.5, alpha=0.95, zorder=4)
    _style_2d(ax)
    title = "Saved linear state"
    if epoch is not None:
        title = rf"Saved state · epoch {int(epoch)}"
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=8)
    return region
