#!/usr/bin/env python
"""Register a downloaded external dataset: verify, extract, hash, record provenance.

    ~/datasets/external/<source>/archives/   the downloaded files (made read-only)
    ~/datasets/external/<source>/raw/        extracted contents (made read-only)
    ~/datasets/external/<source>/integrity.tsv   SHA-256 of every extracted file
    ~/datasets/external/<source>/SOURCE.json     where/when/how obtained, terms, citation

Archives are checked against --expected-sha256/--expected-md5 when given (published or
recorded at download time, e.g. before ``scp``). Extraction refuses absolute paths, ``..``
components and links that point outside raw/ (zip-slip). Nothing is overwritten: an
existing non-empty raw/ or SOURCE.json is an error.

Example:
    python scripts/register_source.py --source firesense \
        --archive ~/datasets/external/firesense/archives/fire_videos.1406.zip \
        --expected-md5 fire_videos.1406.zip=7cfe8286cc4b45193149186bf67ea00d \
        --url https://zenodo.org/records/836749 --method cluster \
        --licence "CC BY 4.0" --tier A --citation "Grammalidis et al. ... doi:10.5281/zenodo.836749"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import tarfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from firewatch.utils.paths import ensure_outside_repo, expand_path

DEFAULT_ROOT = "~/datasets/external"
TIERS = {
    "A": "open licence (CC0 / CC BY)",
    "B": "research use on request / academic-only terms",
    "C": "published by the authors for research, no formal licence",
}


def file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _safe_target(raw: Path, name: str) -> Path:
    target = (raw / name).resolve()
    if (
        os.path.isabs(name)
        or ".." in Path(name).parts
        or not str(target).startswith(str(raw.resolve()) + os.sep)
    ):
        raise ValueError(f"unsafe path in archive: {name!r}")
    return target


def extract(archive: Path, raw: Path) -> int:
    """Extract one archive into raw/<archive stem>/ safely; returns files extracted."""
    sub = raw / archive.name.split(".")[0]
    sub.mkdir(parents=True, exist_ok=False)
    n = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                _safe_target(sub, info.filename)
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ValueError(f"symbolic link in archive: {info.filename!r}")
            zf.extractall(sub)
            n = sum(1 for i in zf.infolist() if not i.is_dir())
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            members = tf.getmembers()
            for m in members:
                _safe_target(sub, m.name)
                if m.issym() or m.islnk() or m.isdev():
                    raise ValueError(f"link or device in archive: {m.name!r}")
            tf.extractall(sub, filter="data")
            n = sum(1 for m in members if m.isfile())
    else:
        raise ValueError(f"{archive}: not a zip or tar archive")
    return n


def make_read_only(root: Path) -> None:
    for p in sorted(root.rglob("*"), reverse=True):
        if p.is_file() and not p.is_symlink():
            p.chmod(p.stat().st_mode & ~0o222)
    for p in sorted([root, *[q for q in root.rglob("*") if q.is_dir()]], reverse=True):
        p.chmod(p.stat().st_mode & ~0o222)


def parse_checks(items: list[str]) -> dict[str, str]:
    out = {}
    for it in items:
        name, sep, value = it.partition("=")
        if not sep:
            raise SystemExit(f"error: expected NAME=HASH, got {it!r}")
        out[name] = value.lower()
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True, help="short name, e.g. lfdn, fireandsmoke")
    p.add_argument("--archive", type=Path, action="append", default=[])
    p.add_argument(
        "--already-extracted",
        type=Path,
        help="register an existing directory instead of archives (copied nowhere)",
    )
    p.add_argument("--expected-sha256", action="append", default=[], metavar="FILE=HEX")
    p.add_argument("--expected-md5", action="append", default=[], metavar="FILE=HEX")
    p.add_argument("--url", required=True)
    p.add_argument("--method", required=True, choices=("cluster", "browser_scp", "email"))
    p.add_argument("--licence", required=True, help="licence or terms as stated by the source")
    p.add_argument("--tier", required=True, choices=sorted(TIERS))
    p.add_argument("--citation", required=True)
    p.add_argument("--terms-file", type=Path, help="saved copy of the terms page")
    p.add_argument("--retrieved-by", default=os.environ.get("USER", "unknown"))
    p.add_argument("--retrieved-utc", help="when downloaded (default: archive mtime)")
    p.add_argument("--notes", default="")
    p.add_argument("--root", default=DEFAULT_ROOT)
    a = p.parse_args(argv)

    base = expand_path(a.root) / a.source
    raw, record = base / "raw", base / "SOURCE.json"
    try:
        ensure_outside_repo(base, "external dataset directory")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if record.exists() or (raw.exists() and any(raw.iterdir())):
        print(f"error: {a.source} is already registered ({base}); nothing changed", file=sys.stderr)
        return 2
    if not a.archive and not a.already_extracted:
        print("error: give --archive (repeatable) or --already-extracted", file=sys.stderr)
        return 2
    sha_exp, md5_exp = parse_checks(a.expected_sha256), parse_checks(a.expected_md5)
    archives = []
    for arc in (x.expanduser() for x in a.archive):
        if not arc.is_file():
            print(f"error: archive not found: {arc}", file=sys.stderr)
            return 2
        info = {
            "file": arc.name,
            "path": str(arc),
            "bytes": arc.stat().st_size,
            "sha256": file_hash(arc),
            "md5": file_hash(arc, "md5"),
        }
        for exp, key in ((sha_exp, "sha256"), (md5_exp, "md5")):
            if arc.name in exp and exp[arc.name] != info[key]:
                print(
                    f"error: {arc.name}: {key} {info[key]} != expected {exp[arc.name]}",
                    file=sys.stderr,
                )
                return 2
            info[f"{key}_verified_against_expected"] = arc.name in exp
        archives.append(info)

    raw.mkdir(parents=True, exist_ok=True)
    extracted = {}
    try:
        for arc in (x.expanduser() for x in a.archive):
            extracted[arc.name] = extract(arc, raw)
    except (ValueError, OSError, zipfile.BadZipFile, tarfile.TarError) as exc:
        print(f"error: extraction failed, raw/ left for inspection: {exc}", file=sys.stderr)
        return 1
    content_root = a.already_extracted.expanduser() if a.already_extracted else raw
    files = sorted(q for q in content_root.rglob("*") if q.is_file())
    with (base / "integrity.tsv").open("x", encoding="utf-8") as fh:
        fh.write("sha256\tbytes\trelative_path\n")
        for f in files:
            fh.write(f"{file_hash(f)}\t{f.stat().st_size}\t{f.relative_to(content_root)}\n")
    retrieved = a.retrieved_utc or (
        datetime.fromtimestamp(
            min(x.expanduser().stat().st_mtime for x in a.archive), timezone.utc
        ).isoformat(timespec="seconds")
        if a.archive
        else None
    )
    payload = {
        "source": a.source,
        "url": a.url,
        "method": a.method,
        "retrieved_utc": retrieved,
        "retrieved_by": a.retrieved_by,
        "registered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "licence_or_terms": a.licence,
        "tier": a.tier,
        "tier_meaning": TIERS[a.tier],
        "redistribution": "not allowed from this project (public repository): code and "
        "aggregate results only"
        if a.tier != "A"
        else "allowed under the licence; still kept out of the public repository by project policy",
        "citation": a.citation,
        "terms_file": str(a.terms_file.expanduser()) if a.terms_file else None,
        "archives": archives,
        "extracted_files": extracted,
        "content_root": str(content_root),
        "files_hashed": len(files),
        "notes": a.notes,
    }
    with record.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    if not a.already_extracted:
        make_read_only(raw)
    for arc in (x.expanduser() for x in a.archive):
        arc.chmod(arc.stat().st_mode & ~0o222)
    print(json.dumps({"source": a.source, "files": len(files), "extracted": extracted}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
