"""Optimizer-update budgets and Ultralytics' automatic optimizer choice (no imports of it).

Controlled comparisons (E0' vs E1) must give every arm the same number of optimizer
updates, not the same number of epochs: an arm with more training images does more updates
per epoch. Ultralytics' dataloader keeps the last partial batch, so one epoch is
``ceil(images / batch)`` batches (gradient accumulation to ``nbs`` scales both arms alike).

``auto_optimizer`` mirrors ``BaseTrainer.build_optimizer`` in Ultralytics 8.4.176 for
``optimizer: auto``: MuSGD(lr=0.01, momentum=0.9) if ``ceil(images / max(batch, nbs)) *
epochs > 10000``, else AdamW with a fitted learning rate. It is a prediction for planning;
the choice actually made is read from the training log (scripts/compare_runs.py).
"""

from __future__ import annotations

import math


def batches_per_epoch(images: int, batch: int) -> int:
    if images <= 0 or batch <= 0:
        raise ValueError("images and batch must be positive")
    return math.ceil(images / batch)


def epochs_for_budget(
    reference_images: int, reference_epochs: int, images: int, batch: int
) -> dict:
    """Epochs for ``images`` so the batch budget matches the reference as closely as possible."""
    budget = batches_per_epoch(reference_images, batch) * reference_epochs
    per = batches_per_epoch(images, batch)
    epochs = max(1, round(budget / per))
    got = per * epochs
    return {
        "reference_batches": budget,
        "batches_per_epoch": per,
        "epochs": epochs,
        "batches": got,
        "relative_difference": round((got - budget) / budget, 5),
    }


def auto_optimizer(images: int, batch: int, epochs: int, nbs: int = 64) -> dict:
    iterations = math.ceil(images / max(batch, nbs)) * epochs
    if iterations > 10000:
        return {"name": "MuSGD", "lr": 0.01, "momentum": 0.9, "iterations": iterations}
    return {
        "name": "AdamW",
        "lr": None,
        "momentum": 0.9,
        "iterations": iterations,
        "note": "lr fitted from the number of classes",
    }
