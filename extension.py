"""Task #4 extensions: 3D boundary/probability overlay, learning replay, overview.

Run after ``main.py --completed``::

    python extension.py

Outputs (in ``outputs/`` unless ``--out`` is given):
* ``extension_overlay.png`` — combines Task #2's q=0.5 plane with Task #3's
  probability probes to answer "where is the classifier uncertain?".
* ``extension_replay.png`` — replays saved (W, b) states at epochs 0/15/300
  together with the training/validation accuracy curves.
* ``figs/pipeline_overview.png`` — a schematic illustration of the full
  data -> model -> visualization pipeline used in the report.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import INK, GRID_COLOR, POINT_COLORS, PROB_CMAP, _style_3d, draw_frame


def _supply_pipeline():
    """Rebuild the exact data/model setup from main.py (no refitting tricks)."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                  stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    return iris, X, y, train, val, scaler, xx, yy, grid, X3, y3, model3


def extension_overlay(out_dir: Path, X3, y3, model3):
    """Overlay the q=0.5 boundary plane on 3D probability probes (slides 54)."""
    fig = plt.figure(figsize=(8.2, 6.2), layout="constrained")
    ax = fig.add_subplot(projection="3d")

    w2, w3, w4 = model3.coef_[0]
    b = model3.intercept_[0]
    x2g, x3g = np.meshgrid(np.linspace(2.0, 3.6, 12), np.linspace(3.0, 7.0, 16))
    x4g = -(w2 * x2g + w3 * x3g + b) / w4
    ax.plot_surface(x2g, x3g, x4g, color="#8AA6A0", alpha=0.30,
                    edgecolor="#5E7A75", linewidth=0.25, shade=True, zorder=1)

    # Probability lattice: the same 11 x 15 x 11 probes as Task #3.
    g2, g3, g4 = np.meshgrid(np.linspace(2.0, 3.6, 11),
                             np.linspace(3.0, 7.0, 15),
                             np.linspace(0.8, 2.6, 11), indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]
    q = model3.predict_proba(probes)[:, list(model3.classes_).index(2)]
    im = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=q,
                    cmap=PROB_CMAP, vmin=0, vmax=1, s=20, alpha=0.60,
                    linewidths=0, depthshade=False, zorder=2)

    idx = np.searchsorted(model3.classes_, y3)
    ax.scatter(X3[:, 0], X3[:, 1], X3[:, 2], s=56, facecolors="none",
               edgecolors=np.asarray(POINT_COLORS[1:])[idx], linewidths=1.4,
               depthshade=False, zorder=4)

    _style_3d(ax, X3)
    ax.set_title(r"Extension A · uncertainty around the $q=0.5$ plane",
                 fontsize=11, fontweight="bold", color=INK, pad=10)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02,
                        ticks=[0.0, 0.5, 1.0])
    cbar.set_label(r"$q=P(\mathrm{virginica}\,|\,x_2,x_3,x_4)$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    fig.savefig(out_dir / "extension_overlay.png", dpi=160)
    plt.close(fig)


def extension_replay(out_dir: Path, X, y, train, val, scaler, xx, yy, grid):
    """Replay saved (W, b) states and connect region changes to accuracy."""
    states = np.load(Path(__file__).parent / "data" / "learning_states.npz")
    weights, biases = states["weights"], states["biases"]
    history = np.genfromtxt(Path(__file__).parent / "data" / "learning_history.csv",
                            delimiter=",", names=True)
    epochs = [0, 15, 300]  # checkpoints reported in the lecture (slide 57)

    fig = plt.figure(figsize=(10.0, 7.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.72], hspace=0.28, wspace=0.24)

    for col, e in enumerate(epochs):
        ax = fig.add_subplot(gs[0, col])
        state = {"W": weights[e], "b": biases[e], "epoch": e, "scaler": scaler}
        draw_frame(ax, state, grid, xx.shape, X, y)
        if col > 0:
            ax.set_ylabel("")
        if col > 0:
            ax.set_yticklabels([])

    # Accuracy curves share the horizontal epoch axis with the three snapshots.
    ax = fig.add_subplot(gs[1, :])
    ep = history["epoch"]
    ax.plot(ep, history["train_accuracy"] * 100, color=POINT_COLORS[1],
            linewidth=2.0, label="Training (105 flowers)")
    ax.plot(ep, history["val_accuracy"] * 100, color=POINT_COLORS[2],
            linewidth=2.0, label="Validation (45 flowers)")
    for e in epochs:
        row = history["epoch"] == e
        ax.axvline(e, color=INK, linestyle="--", linewidth=0.9, alpha=0.55)
        ax.scatter([e], [history["val_accuracy"][row][0] * 100],
                   s=48, color=POINT_COLORS[2], edgecolors="white", zorder=5)
        ax.annotate(rf"ep {e}: {history['val_accuracy'][row][0]*100:.1f}%",
                    (e, history["val_accuracy"][row][0] * 100),
                    xytext=(6, 10), textcoords="offset points", fontsize=8.5,
                    color=INK,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white",
                              ec=GRID_COLOR, alpha=0.9))
    ax.set_xlim(-5, 305)
    ax.set_ylim(20, 105)
    ax.set_xlabel("Epoch (saved linear classifier state)", fontsize=10)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Learning history of the saved linear model", fontsize=10.5,
                 fontweight="bold", color=INK, pad=6)
    ax.grid(True, color=GRID_COLOR, linewidth=0.7)
    ax.legend(loc="lower right", fontsize=9, frameon=True, facecolor="white",
              edgecolor=GRID_COLOR)
    fig.savefig(out_dir / "extension_replay.png", dpi=160)
    plt.close(fig)


def pipeline_overview(out_dir: Path):
    """A clean schematic illustration of the whole experiment for the report."""
    fig, ax = plt.subplots(figsize=(11.2, 3.6), layout="constrained")
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.1, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle, fill, edge, title_color=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fill, edgecolor=edge, linewidth=1.4))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8.2, color=INK)

    def arrow(x1, x2, y=2.0):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>",
                                     mutation_scale=14, linewidth=1.4,
                                     color=INK))

    box(0.2, 1.15, 2.1, 1.7, "Iris data", "150 flowers · 4 features\n(cm)",
        "#EDF3F7", "#9FB7C4")
    box(2.8, 1.15, 2.0, 1.7, "Split & scale", "105 train / 45 val\nStandardScaler",
        "#E8F5EF", "#78B39B")
    box(5.3, 2.35, 2.2, 1.35, "2D classifiers", "Logistic regression\nRandom forest",
        "#FCEEE3", "#E2A574")
    box(5.3, 0.55, 2.2, 1.35, "3D binary model", "x2, x3, x4 in cm\nversicolor vs virginica",
        "#FCEEE3", "#E2A574")
    box(8.05, 2.35, 3.7, 1.35, "Task #1 · 2D views",
        "Decision regions · P(setosa/versicolor/virginica)", "#E7F2EC", "#78B39B")
    box(8.05, 0.55, 3.7, 1.35, "Tasks #2-#4 · 3D views",
        "q=0.5 plane · 3D q · overlay · learning replay", "#E7F2EC", "#78B39B")

    arrow(2.3, 2.8)
    arrow(4.8, 5.3, 2.55)
    arrow(4.8, 5.3, 1.25)
    arrow(7.5, 8.05, 2.55)
    arrow(7.5, 8.05, 1.25)

    ax.text(6.0, 4.15, "From Iris measurements to classifier geometry",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=INK)
    ax.text(6.0, 0.12, "Pastel = predicted species · viridis = probability 0→1 · "
            "outlined / filled dots = measured flowers",
            ha="center", va="center", fontsize=8.2, color="#52646A")

    fig.savefig(Path(__file__).parent / "figs" / "pipeline_overview.png", dpi=180)
    plt.close(fig)


def probability_compare_fig(out_dir: Path):
    """Place the two P(virginica) panels side by side for a direct comparison."""
    crops = []
    for name in ("logistic_probabilities", "forest_probabilities"):
        im = Image.open(out_dir / f"{name}.png")
        crops.append(im.crop((1290, 0, im.width, im.height)))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained")
    for ax, crop, title in zip(axes, crops,
                               ("(a) Logistic regression", "(b) Random forest")):
        ax.imshow(crop)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, pad=6)
        ax.axis("off")
    fig_dir = Path(__file__).parent / "figs"
    fig_dir.mkdir(exist_ok=True, parents=True)
    fig.savefig(fig_dir / "prob_virginica_compare.png", dpi=150)
    plt.close(fig)


def print_diagnostics(X, y, train, val, scaler):
    """Print numbers quoted in the report so every claim is reproducible."""
    from sklearn.ensemble import RandomForestClassifier
    models = {
        "logistic": LogisticRegression(max_iter=500).fit(
            scaler.transform(X[train]), y[train]),
        "forest": RandomForestClassifier(n_estimators=100, random_state=42).fit(
            scaler.transform(X[train]), y[train]),
    }
    for name, m in models.items():
        err = np.where(m.predict(scaler.transform(X[val])) != y[val])[0]
        p_a = m.predict_proba(scaler.transform([[5.0, 1.2]]))[0]
        print(f"{name}: val {m.score(scaler.transform(X[val]), y[val]):.4f}, "
              f"errors at val positions {err}, "
              f"true species {y[val][err]}, "
              f"P(A)={np.round(p_a, 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris, X, y, train, val, scaler, xx, yy, grid, X3, y3, model3 = _supply_pipeline()
    extension_overlay(args.out, X3, y3, model3)
    extension_replay(args.out, X, y, train, val, scaler, xx, yy, grid)
    pipeline_overview(args.out)
    probability_compare_fig(args.out)
    print("SAVED extension_overlay, extension_replay, figs/*")
    print_diagnostics(X, y, train, val, scaler)


if __name__ == "__main__":
    main()
