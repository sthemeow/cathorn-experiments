#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD/.fs"
export UV_CACHE_DIR="$base/cache" UV_PYTHON_INSTALL_DIR="$base/python" XDG_CACHE_HOME="$base/xdg"
mkdir -p "$base"
repo="$base/FoundationStereo"
rev=6e8806816b533e4d13ddbb95ffa907b797060a62
if [[ ! -d "$repo/.git" ]]; then
  git init -q "$repo"
  git -C "$repo" fetch --depth 1 https://github.com/NVlabs/FoundationStereo "$rev"
fi
git -C "$repo" checkout --detach "$rev"
# 使用项目自带的 DINOv2；完整 checkpoint 严格加载全部参数。
sed -i "s@torch.hub.load('facebookresearch/dinov2',@torch.hub.load(os.path.join(os.path.dirname(__file__), '../dinov2'), source='local', model=@" "$repo/depth_anything/dpt.py"
sed -i "s/'edgenext_small', pretrained=True/'edgenext_small', pretrained=False/" "$repo/core/extractor.py"
# 只在点云导出函数中导入 Open3D，避免推理安装可视化依赖。
sed -i '/^ *import open3d as o3d$/d; /  cloud = o3d.geometry.PointCloud()/i\  import open3d as o3d' "$repo/Utils.py"
sed -i '/^import pandas as pd$/d; /^import os, sys, time,torch/s/,trimesh,/,/; /^import os, sys, time,torch/s/,joblib,/,/' "$repo/Utils.py"
[[ -x "$base/venv/bin/python" ]] || uv venv --python 3.11 "$base/venv"
uv pip install --python "$base/venv/bin/python" -r fs.freeze
weights="$base/weights/11-33-40"
mkdir -p "$weights"
for pair in '1kVuORLuJI0aqz6u5ZrbyE960IBLTw3P9 cfg.yaml' '1Ei-EBaF3EQA977zdjbXdmoXE7WuyJ1ib model_best_bp2.pth'; do
  read -r drive_id name <<< "$pair"
  [[ -s "$weights/$name" ]] || "$base/venv/bin/gdown" "$drive_id" -O "$weights/$name"
done
(cd "$weights" && sha256sum -c <<'SUMS'
d34a3ddce507409de8955971185e5881c913a1c9e701476c6ac0d298ac4ea4da  cfg.yaml
8d7850b9dc68d1366722a02a39745704b1db41471211be6abd93ef463727e6be  model_best_bp2.pth
SUMS
)
