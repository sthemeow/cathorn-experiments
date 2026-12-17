#!/usr/bin/env bash
# Run from a dedicated read-only checkout on the static server.
set -euo pipefail
cd "$(dirname "$0")/.."
data=$(realpath -e "${1:?private data directory required}")
site=$(realpath -m "${2:?release parent directory required}")
mkdir -p "$site/releases"
exec 9>"$site/.sync.lock"
flock -n 9 || exit 0
[[ ! -e "$site/current" || -L "$site/current" ]] || { echo "current must be a symlink"; exit 1; }
git fetch origin refs/heads/main
rev=$(git rev-parse FETCH_HEAD)
tmp=$(mktemp -d "$site/releases/build.XXXXXXXX")
trap 'git worktree remove --force "$tmp/source" >/dev/null 2>&1 || true; rm -rf -- "$tmp"' EXIT
git worktree add --detach "$tmp/source" "$rev"
python3 "$tmp/source/scripts/build.py" "$data" "$tmp/site"
if cmp -s "$tmp/site/release.json" "$site/current/release.json"; then exit 0; fi
name="$rev-${tmp##*.}"
mv "$tmp/site" "$site/releases/$name"
ln -s "releases/$name" "$tmp/new"
mv -Tf "$tmp/new" "$site/current"
echo "Active release $name"
