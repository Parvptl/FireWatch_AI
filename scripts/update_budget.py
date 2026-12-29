#!/usr/bin/env python
"""Epochs that give an arm the same optimizer-update budget as a reference arm.

Example (E1 vs E0'):
    python scripts/update_budget.py --reference-images 14676 --reference-epochs 100 \
        --images 16176 --batch 32
"""

from __future__ import annotations

import argparse
import json
import sys

from firewatch.training.budget import auto_optimizer, epochs_for_budget


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--reference-images", type=int, required=True)
    p.add_argument("--reference-epochs", type=int, required=True)
    p.add_argument("--images", type=int, required=True)
    p.add_argument("--batch", type=int, required=True)
    p.add_argument("--nbs", type=int, default=64)
    a = p.parse_args(argv)
    plan = epochs_for_budget(a.reference_images, a.reference_epochs, a.images, a.batch)
    ref_opt = auto_optimizer(a.reference_images, a.batch, a.reference_epochs, a.nbs)
    opt = auto_optimizer(a.images, a.batch, plan["epochs"], a.nbs)
    plan.update(
        predicted_auto_optimizer_reference=ref_opt,
        predicted_auto_optimizer=opt,
        same_optimizer=(ref_opt["name"], ref_opt["lr"], ref_opt["momentum"])
        == (opt["name"], opt["lr"], opt["momentum"]),
    )
    print(json.dumps(plan, indent=2))
    return 0 if plan["same_optimizer"] else 1


if __name__ == "__main__":
    sys.exit(main())
