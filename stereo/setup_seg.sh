#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .seg
uv venv --allow-existing --python 3.11 .seg/venv
uv pip install --python .seg/venv/bin/python -r seg.freeze
download_checked() {
  if [[ ! -s .seg/$1 ]]; then
    curl -fsSL --retry 3 "$2" -o ".seg/$1.part"
    echo "$3  .seg/$1.part" | sha256sum -c -
    mv ".seg/$1.part" ".seg/$1"
  fi
  echo "$3  .seg/$1" | sha256sum -c -
}
download_checked trans.pth https://huggingface.co/InSAI-Lab/Trans4trans/resolve/a5583a152bb6b598c57febfe948473de4d6e5577/trans10kv2/model_trans.pth 141bb61c9d9252de2135a6dec54e01ba512d18f9ab128c4376f5993db499f159
download_checked sam3.pt https://www.modelscope.cn/models/facebook/sam3/resolve/master/sam3.pt 9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
