#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .see
cd .see
export UV_CACHE_DIR="$PWD/cache" UV_PYTHON_INSTALL_DIR="$PWD/python" XDG_CACHE_HOME="$PWD/xdg"
rev=f7508f28ace7d0219b365b2274ff3e6f47c9bc05
if [[ ! -d src/.git ]]; then
    git init -q src
    git -C src fetch --depth 1 https://github.com/YumengHe/SeeClear "$rev"
    git -C src checkout --detach "$rev"
fi
[[ $(git -C src rev-parse HEAD) == "$rev" ]] || { echo "Unexpected SeeClear revision" >&2; exit 1; }
[[ -x venv/bin/python ]] || uv venv --python 3.11 venv
uv pip install --python venv/bin/python -r ../see.freeze
mkdir -p src/pretrained_models/clip-vit-large-patch14
cd src/pretrained_models
get_file() {
    local base=$1 name=$2 sha=$3
    if [[ ! -f "$name" ]]; then
        curl --fail --location --retry 4 --continue-at - "$base/${name##*/}" -o "$name.part"
        echo "$sha  $name.part" | sha256sum -c -
        mv "$name.part" "$name"
    else
        echo "$sha  $name" | sha256sum -c -
    fi
}
see=https://huggingface.co/2bidoubi/SeeClear-weights/resolve/da90927c8dd05b27349a19e6a9340838cfcff660
clip=https://huggingface.co/openai/clip-vit-large-patch14/resolve/32bd64288804d66eefd0ccbe215aa642df71cc41
get_file "$see" seeclear_opacification.ckpt 1998aeb4b2ac41cb91e0fee5f62ea397b4792003b3afaa4e1b929f273ce7d568
get_file "$see" mask_refiner.pth 7a2431eeae798c223899de395771ec063fc30e55a4a7e83b495d131f175f3db1
get_file "$clip" clip-vit-large-patch14/config.json 8a09b467700c58138c29d53c605b34ebc69beaadd13274a8a2af8ad2c2f4032a
get_file "$clip" clip-vit-large-patch14/model.safetensors a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb
