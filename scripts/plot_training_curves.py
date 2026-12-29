#!/usr/bin/env python
"""Train and validation curves from Ultralytics ``results.csv`` files (report figures).

One figure per run: train vs val loss (box, cls, l1 for YOLO26) on shared axes per loss, and the
validation detection metrics (precision, recall, mAP50, mAP50-95). The selected epoch is marked.

    python scripts/plot_training_curves.py --run NAME=RUN_DIR[:SELECT] ... --out report/figures
    python scripts/plot_training_curves.py --lineage NAME=RUN_DIR ... --out report/figures

SELECT is ``best`` (highest val mAP50-95, Ultralytics' best.pt) or ``last``. ``--lineage`` draws
consecutive fine-tuning stages on one cumulative epoch axis (each stage starts from the previous
stage's checkpoint).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN, VAL = "#2a78d6", "#eb6834"  # categorical slots 1 and 2 (validated pair)
METRICS = [
    ("metrics/precision(B)", "Precision"),
    ("metrics/recall(B)", "Recall"),
    ("metrics/mAP50(B)", "mAP50"),
    ("metrics/mAP50-95(B)", "mAP50-95"),
]
METRIC_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


def read(run_dir: Path) -> dict[str, list[float]]:
    with (Path(run_dir) / "results.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    cols = {k.strip(): [] for k in rows[0]}
    for r in rows:
        for k, v in r.items():
            cols[k.strip()].append(float(v))
    return cols


def losses(cols) -> list[str]:
    return [k.split("/", 1)[1] for k in cols if k.startswith("train/") and f"val/{k[6:]}" in cols]


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel("epoch", fontsize=8, color=MUTED)


def plot_run(name: str, run_dir: Path, select: str, out: Path, note: str = "") -> dict:
    c = read(run_dir)
    ep = [int(e) for e in c["epoch"]]
    m = c["metrics/mAP50-95(B)"]
    sel_i = max(range(len(m)), key=m.__getitem__) if select == "best" else len(m) - 1
    ls = losses(c)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.4), constrained_layout=True)
    axes = list(axs.flat)[: len(ls) + 1]
    for ax, k in zip(axes, ls, strict=False):
        ax.plot(ep, c[f"train/{k}"], color=TRAIN, lw=2, label="train")
        ax.plot(ep, c[f"val/{k}"], color=VAL, lw=2, label="val")
        ax.axvline(ep[sel_i], color=MUTED, lw=1, ls="--")
        style(ax, f"{k.replace('_', ' ')}")
        ax.legend(frameon=False, fontsize=8)
    ax = axes[-1]
    for (k, lab), col in zip(METRICS, METRIC_COLORS, strict=True):
        ax.plot(ep, c[k], color=col, lw=2, label=f"{lab}  {c[k][sel_i]:.3f}")
    ax.axvline(ep[sel_i], color=MUTED, lw=1, ls="--")
    style(ax, "validation metrics")
    ax.set_ylim(0, 1)
    ax.legend(
        frameon=False, fontsize=8, loc="lower right", title="at selected epoch", title_fontsize=7
    )
    fig.suptitle(
        f"{name}: train vs val (dashed = selected epoch {ep[sel_i]}, {select}.pt){note}",
        fontsize=11,
        color=INK,
        x=0.01,
        ha="left",
    )
    path = out / f"curves_{name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {
        "name": name,
        "epochs": len(ep),
        "selected_epoch": ep[sel_i],
        "select": select,
        **{lab: round(c[k][sel_i], 4) for k, lab in METRICS},
        "figure": str(path),
    }


def plot_lineage(stages: list[tuple[str, Path]], out: Path, title: str) -> Path:
    data = [(n, read(d)) for n, d in stages]
    ls = losses(data[0][1])
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.6), constrained_layout=True)
    axes = list(axs.flat)[: len(ls) + 1]
    offset, bounds = 0, []
    for n, c in data:
        ep = [offset + int(e) for e in c["epoch"]]
        for ax, k in zip(axes, ls, strict=False):
            ax.plot(
                ep, c[f"train/{k}"], color=TRAIN, lw=1.6, label="train" if offset == 0 else None
            )
            ax.plot(ep, c[f"val/{k}"], color=VAL, lw=1.6, label="val" if offset == 0 else None)
        axes[-1].plot(
            ep,
            c["metrics/mAP50(B)"],
            color=METRIC_COLORS[2],
            lw=1.6,
            label="val mAP50" if offset == 0 else None,
        )
        axes[-1].plot(
            ep,
            c["metrics/mAP50-95(B)"],
            color=METRIC_COLORS[3],
            lw=1.6,
            label="val mAP50-95" if offset == 0 else None,
        )
        bounds.append((offset, ep[-1], n))
        offset = ep[-1]
    for ax, t in zip(axes, [*[k.replace("_", " ") for k in ls], "validation mAP"], strict=True):
        for i, (a, _b, n) in enumerate(bounds):
            if i:
                ax.axvline(a + 0.5, color=MUTED, lw=1, ls=":")
            ax.text(
                a + 1,
                1.0,
                n,
                transform=ax.get_xaxis_transform(),
                fontsize=6.5,
                color=MUTED,
                va="top",
                rotation=90,
            )
        style(ax, t)
        ax.set_xlabel("cumulative epoch", fontsize=8, color=MUTED)
        ax.legend(frameon=False, fontsize=8, loc="center right")
    axes[-1].set_ylim(0, 1)
    fig.suptitle(title, fontsize=11, color=INK, x=0.01, ha="left")
    path = out / "curves_lineage.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", action="append", default=[], help="NAME=RUN_DIR[:best|last]")
    p.add_argument(
        "--lineage", action="append", default=[], help="NAME=RUN_DIR (in training order)"
    )
    p.add_argument("--lineage-title", default="Training lineage: train vs val per stage")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.run:
        name, rest = spec.split("=", 1)
        d, _, sel = rest.partition(":")
        print(plot_run(name, Path(d).expanduser(), sel or "best", out))
    if a.lineage:
        st = [(s.split("=", 1)[0], Path(s.split("=", 1)[1]).expanduser()) for s in a.lineage]
        print(plot_lineage(st, out, a.lineage_title))


if __name__ == "__main__":
    main()
