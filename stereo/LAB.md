# LabUtopia 双目数据

## 可复现的静态移植版

在 Linux x86-64、已装 uv、curl、LLVM 的环境中，从脚本所在目录执行以下命令。请使用空的输出目录，重跑会覆盖同名文件和清单。

```bash
bash setup_lab.sh
.lab/venv/bin/python lab.py --out labdata
.lab/venv/bin/python lab_check.py labdata
```

[LabUtopia 论文](https://arxiv.org/abs/2505.22634)由 Rui Li 等人发表。脚本直接下载[官方 USD 场景](https://github.com/Rui-li023/LabUtopia/blob/8df72784265c375a327ffa3f0a0cf8c676f229a7/assets/chemistry_lab/lab_001/lab_001.usd)，按 Git LFS 记录核验 SHA-256。依照[上游说明](https://github.com/Rui-li023/LabUtopia/tree/8df72784265c375a327ffa3f0a0cf8c676f229a7)，代码采用 MIT 许可，场景资产采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，限非商业用途。使用或再分发衍生数据时请保留署名、许可链接及修改说明。

**修改说明**　OpenUSD 读取原场景的实验桌、两个锥形瓶（conical_bottle02、conical_bottle03）和一个量筒（graduated_cylinder_03），保留世界坐标中的尺度和朝向，将器皿移至桌面。原玻璃材质绑定用于确认对象类型。Mitsuba 3 的 CPU 路径追踪器将器皿统一渲染为折射率 1.5 的无色介质，重设桌面材质、照明、纹理垫及背景板。未加载机器人、外部柜体或其他资产，未模拟运动或液体。四帧来自同一静态摆放的不同观察角度，不能代表原生 Isaac Sim 画质、原版任务结果或跨场景表现。RGB 仍含有限采样噪声。

默认 640×384，96 次采样/像素，随机种子 137。参数可通过 `--frames`、`--spp`、`--seed` 等调整。相机平行，水平基线 0.055 m，焦距 fx=fy=650 px，像素中心以整数编号时主点 (319.5,191.5)。清单 `frames.jsonl` 每行一帧，所有路径相对清单。left/right 为 RGB PNG，mask/mask_right 为左右图首个命中对象属于玻璃的二值 PNG（255 为玻璃）。depth 为左图 float32 H×W 的光轴深度，单位米，射线未命中时为 NaN。用相同相机按像素中心发射射线，取折射之前的首个交点，边缘标签没有抗锯齿。

默认四帧各有 3.9 万余个左图玻璃像素，玻璃深度约 0.572–0.849 m。检查脚本将左图玻璃按 x’=x−fx·baseline_m/depth 投到右图，取最近像素，落入右图玻璃掩码的比例为 99.34%–99.59%。该检查允许轮廓量化和遮挡误差，只验证标注几何的一致性，不衡量模型精度。

## 原生 Isaac Sim 5.1 路径

请使用具备 NVIDIA RTX 驱动及 Vulkan 支持的主机，并自行审阅 NVIDIA 许可。以下依据[官方安装与采集说明](https://github.com/Rui-li023/LabUtopia/blob/8df72784265c375a327ffa3f0a0cf8c676f229a7/README.md)，假设已安装 conda、Git LFS。完整资产和依赖体积较大，请使用独立环境。

```bash
git clone https://github.com/Rui-li023/LabUtopia.git
cd LabUtopia
git checkout 8df72784265c375a327ffa3f0a0cf8c676f229a7
git lfs pull
conda create -n labutopia python=3.11 -y
conda activate labutopia
python -m pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
python -m pip install -r requirements.txt
python -m isaacsim --generate-vscode-settings
# 官方机器人任务原始采集，相机配置见 config/level1_pick.yaml
python main.py --config-name level1_pick
```

官方任务默认多视角相机未构成平行双目。若从本目录克隆仓库，可在上述环境、仓库目录中另行运行以下静态双目采集脚本，输出目录须尚不存在。

```bash
python ../isaac_capture.py --usd assets/chemistry_lab/lab_001/lab_001.usd --out ../isaacdata
```

原生脚本使用单个烧杯和独立相机设置。当前仅用 OpenUSD 检查了烧杯变换、相机和材质绑定片段，未运行 Isaac Sim 渲染及 Replicator 标注，不能将移植版数字归于原生路径。
