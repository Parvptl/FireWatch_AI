#!/usr/bin/env python
"""Build a composite training view from an experiment config's ``composite:`` section.

The view takes D-Fire images and sanitised labels from an existing FireWatch view through
explicit split lists (e.g. the C1 v2 reduced-leakage split) and, optionally, adds reviewed
external negatives to train from a validated provenance manifest. See
src/firewatch/data/composite_view.py for the rules. Nothing is modified outside the new
output directory; an existing output directory is never overwritten.

Example:
    python scripts/build_composite_view.py --config configs/e1_hardneg.yaml
    python scripts/build_composite_view.py --config configs/e0p_c1v2.yaml --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys

from firewatch.data.composite_view import build_composite_view
from firewatch.data.yolo_view import ViewError
from firewatch.utils.config import ConfigError, load_config
from firewatch.utils.paths import ensure_outside_repo, expand_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", required=True)
    p.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    a = p.parse_args(argv)
    try:
        cfg = load_config(a.config)
    except (ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    comp = cfg.get("composite")
    if not isinstance(comp, dict):
        print(f"error: {a.config} has no 'composite' section", file=sys.stderr)
        return 2
    try:
        out = expand_path(comp["output"])
        ensure_outside_repo(out, "composite view")
        kwargs = dict(
            base_view=expand_path(comp["base_view"]),
            split_lists={k: expand_path(v) for k, v in comp["split_lists"].items()},
            out_dir=out,
            class_names=cfg["dataset"]["class_names"],
            train_split=comp.get("train_split", "train"),
            val_split=comp.get("val_split", "val"),
            extra_manifest=expand_path(comp["extra_manifest"])
            if comp.get("extra_manifest")
            else None,
            extra_manifest_sha256=comp.get("extra_manifest_sha256"),
            extra_cap=int(comp.get("extra_cap", 0)),
            max_background_share=float(comp.get("max_background_share", 0.5)),
            protected_distance=int(comp.get("protected_distance", 4)),
            allow_machine_policy_negatives=comp.get("allow_machine_policy_negatives", False)
            is True,
        )
    except (KeyError, TypeError, ValueError) as exc:
        print(f"error: invalid composite section: {exc!r}", file=sys.stderr)
        return 2
    if kwargs["extra_cap"] > 0 and not (
        kwargs["extra_manifest"] and kwargs["extra_manifest_sha256"]
    ):
        print(
            "error: extra_cap > 0 requires extra_manifest and extra_manifest_sha256 "
            "(a validated provenance manifest); refusing to build a view without them",
            file=sys.stderr,
        )
        return 2
    if a.dry_run:
        print(
            json.dumps(
                {
                    k: str(v) if not isinstance(v, dict) else {x: str(y) for x, y in v.items()}
                    for k, v in kwargs.items()
                },
                indent=2,
            )
        )
        return 0
    try:
        manifest = build_composite_view(**kwargs)
    except (ViewError, OSError) as exc:
        print(f"error: could not build composite view: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "view": manifest["view_root"],
                "splits": {
                    k: {x: v[x] for x in ("images", "background", "external")}
                    for k, v in manifest["splits"].items()
                },
                "train_background_share": manifest["train_background_share"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
