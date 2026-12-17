#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab
cd .lab
revision=8df72784265c375a327ffa3f0a0cf8c676f229a7
hash=26212d40a78cd28f2bc3a38b2e06f05875b3096501c7d6dd5ccbe9a6e9019983
if [ ! -f lab_001.usd ]; then
    curl -fLSs --retry 3 "https://media.githubusercontent.com/media/Rui-li023/LabUtopia/${revision}/assets/chemistry_lab/lab_001/lab_001.usd" -o lab_001.part
    echo "$hash  lab_001.part" | sha256sum -c -
    mv lab_001.part lab_001.usd
fi
echo "$hash  lab_001.usd" | sha256sum -c -
if [ ! -e venv/bin/python ]; then uv venv --python 3.11 venv; fi
uv pip install --python venv/bin/python usd-core==26.11 numpy==2.4.6 pillow==13.0.0 mitsuba==3.9.1
