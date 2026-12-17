#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash setup_lab.sh
mkdir -p extra
if [[ ! -s extra/lab_003.usd ]]; then
  curl -fsSL --retry 3 'https://media.githubusercontent.com/media/Rui-li023/LabUtopia/8df72784265c375a327ffa3f0a0cf8c676f229a7/assets/chemistry_lab/lab_003/lab_003.usd' -o extra/lab_003.usd
fi
echo "f18a82c8ffc1cea513fe5ac7c1cd32cf5f2dd3aef8d74eb941432e827fb76d09  extra/lab_003.usd" | sha256sum -c -
