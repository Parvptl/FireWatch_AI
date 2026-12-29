#!/usr/bin/env bash
# Build the course submission ZIP: <TEAM_ID>_Project.zip in dist/.
#
#   bash scripts/package_submission.sh TEAM_ID
#
# Contents: every file Git tracks or would track (source, configs, docs, tests, report), plus the
# files that are deliberately kept out of Git: weights/firewatch_final.pt (dereferenced copy) and
# examples/clips/*.mp4. The ZIP has one top-level folder, <TEAM_ID>_Project/.
set -euo pipefail
TEAM=${1:?usage: package_submission.sh TEAM_ID}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME="${TEAM}_Project"
STAGE="$ROOT/dist/$NAME"
cd "$ROOT"

[ -f weights/firewatch_final.pt ] || { echo "missing weights/firewatch_final.pt" >&2; exit 1; }
[ -f report/REPORT.pdf ] || { echo "missing report/REPORT.pdf" >&2; exit 1; }
ls examples/clips/*.mp4 >/dev/null 2>&1 || { echo "missing examples/clips/*.mp4" >&2; exit 1; }

rm -rf "$STAGE" "$ROOT/dist/$NAME.zip"
mkdir -p "$STAGE"
# Tracked + untracked-but-not-ignored files (the working tree as it would be committed).
git ls-files -co --exclude-standard -z | while IFS= read -r -d '' f; do
  [ -e "$f" ] || continue
  mkdir -p "$STAGE/$(dirname "$f")"
  cp -p "$f" "$STAGE/$f"
done
mkdir -p "$STAGE/weights" "$STAGE/examples/clips"
cp -L weights/firewatch_final.pt "$STAGE/weights/firewatch_final.pt"
cp -L examples/clips/*.mp4 "$STAGE/examples/clips/"
( cd "$STAGE" && sha256sum weights/firewatch_final.pt examples/clips/*.mp4 > SHA256SUMS )

( cd "$ROOT/dist" && python3 -c "
import os, sys, zipfile
name = sys.argv[1]
with zipfile.ZipFile(name + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk(name):
        for f in sorted(fs):
            z.write(os.path.join(d, f))
" "$NAME" )
echo "built $ROOT/dist/$NAME.zip ($(du -h "$ROOT/dist/$NAME.zip" | cut -f1))"
