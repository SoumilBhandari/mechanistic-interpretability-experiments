#!/bin/bash
# Nightly copy of our Delta results and logs to the external drive (docs/STORAGE.md, delta-mirror/). Reads Delta, never writes
# there. Nothing is deleted from the mirror: a file that changed on Delta is replaced and its old copy kept in changed/<date>/.
# The drive is not encrypted, so private or unreviewed files are left out:
#   repo_c (its results are private until released), the old-history bundle in archive/, checkouts' code and data,
#   and F1's replies_*.jsonl (they stay on Delta until reviewed: PREREG_F1_STAGE0.md, addendum 2f item 4).
#   bash scripts/delta_mirror.sh        exit 0 = copied, or the drive is not mounted (said, nothing done); 1 = a problem
# MANIFEST.tsv: path, sha256, size, date, reason. bash 3.2, macOS rsync (it sends --backup-dir to Delta's shell unquoted,
# so that path is relative and has no space).
set -uo pipefail
DRIVE=${DRIVE:-/Volumes/Research Archive}
HOST=${HOST:-delta}
SRC=${SRC:-/work/hdd/bkfk/sbhandari6}
BUDGET_KB=${BUDGET_KB:-41943040}          # 40 GB
MOUNTS=${MOUNTS:-mount}
RSYNC=${RSYNC:-rsync}
die() { echo "ABORT: $*" >&2; exit 1; }

$MOUNTS | grep -qF " on $DRIVE (" || { echo "delta mirror: $DRIVE is not mounted, nothing done"; exit 0; }
DEST=$DRIVE/delta-mirror
[ -d "$DEST" ] || die "no folder $DEST"
used=$(du -sk "$DEST" | cut -f1) || die "cannot measure $DEST"
[ "$used" -lt "$BUDGET_KB" ] || die "the mirror holds $used KB, over its budget of $BUDGET_KB KB"
DAY=$(date +%F)
export RSYNC_RSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"     # a dead link ends the run
mkdir -p "$DEST/current" "$DEST/changed" || die "cannot write to $DEST"
rules=(--exclude=/repo_c/ --exclude='replies_*.jsonl' --exclude='*paper_c*' --exclude='*seal*' --exclude=__pycache__/
       --include='/repo_*/' --include=/mechanistic-interpretability-experiments/
       --include='/*/collusion-neurons/' --include='/*/collusion-neurons/results/' --include='/*/collusion-neurons/results/cloud/***'
       --include='/f1_stage0/***' --include='/streams/***' --include='/dryrun/***' --include='/budget/***' --include='/out/***'
       --exclude='*')
$RSYNC -rt --prune-empty-dirs --backup --backup-dir="../changed/$DAY" "${rules[@]}" "$HOST:$SRC/" "$DEST/current/" \
  || die "rsync failed: the mirror may be incomplete until the next run"
bad=$(find "$DEST" \( -path '*/repo_c/*' -o -name 'replies_*.jsonl' -o -iname '*paper_c*' -o -iname '*seal*' \) | head -3)
[ -z "$bad" ] || die "an excluded file is in the mirror: $bad"
( cd "$DEST" && printf 'path\tsha256\tsize\tdate\treason\n' > MANIFEST.tmp &&
  find current changed -type f | LC_ALL=C sort | while IFS= read -r f; do
    printf '%s\t%s\t%s\t%s\tDelta mirror\n' "$f" "$(shasum -a 256 < "$f" | cut -d' ' -f1)" "$(stat -f %z "$f")" "$(stat -f %Sm -t %F "$f")"
  done >> MANIFEST.tmp && mv MANIFEST.tmp MANIFEST.tsv ) || die "cannot write the manifest"
echo "delta mirror: $(($(wc -l < "$DEST/MANIFEST.tsv") - 1)) files, $(du -sh "$DEST" | cut -f1)"
