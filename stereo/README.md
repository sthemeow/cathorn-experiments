# SeeClear 能否改善 FoundationStereo 对透明器皿的测距？

使用 [LabUtopia](https://arxiv.org/abs/2505.22634) 的器皿几何构造已校正双目图，用同一份 [FoundationStereo](https://arxiv.org/abs/2501.09898) 权重比较三组输入。原始 [SeeClear](https://arxiv.org/abs/2603.19547) 研究单目估深。本实验只取它的不透明化与掩码细化模块，两眼分别处理，再做双目匹配。**实验假设透明区域已知**，测量的是给定分割掩码时的收益。

|组别|左右图输入|用途|
|---|---|---|
|base|原始 RGB|基线|
|control|各自仿真掩码内填 RGB (127,127,127)|隔离掩码轮廓和遮挡原有纹理的影响|
|treated|SeeClear 处理各自的 RGB 与掩码，左右同种子|检验生成外观对双目匹配的增益或损害|

## 启动

Linux x86-64，NVIDIA CUDA 驱动，uv，Git，curl。首次运行需下载大型模型与依赖。脚本创建四个独立的 Python 3.11 环境。已配好的机器从评测命令开始即可。

```bash
bash setup_eval.sh
bash setup_lab.sh
bash setup_fs.sh
bash setup_see.sh
.eval/bin/python -m unittest
```

生成的 labdata 为**静态移植版**。它直接读取 lab_001 的 USD 网格，使用 Mitsuba 重设材质、摆放、背景、照明和相机。重新生成数据可执行以下命令。保留现有样本时跳过此步。

```bash
.lab/venv/bin/python lab.py --out labdata --frames 4 --spp 96 --seed 137
.lab/venv/bin/python lab_check.py labdata
```

使用新输出目录，按原图、填灰、SeeClear 编辑、编辑后匹配的顺序串行运行。模型在各自进程退出时释放显存。

```bash
.eval/bin/python audit.py labdata/frames.jsonl
.eval/bin/python run.py --manifest labdata/frames.jsonl --out runs/seed42 --seed 42
```

中断后可在原命令末尾加 `--resume`。它检查数据内容、脚本、种子与输出文件是否存在。更换权重、依赖或手改中间结果后须换目录。正式验证建议固定视角集，再用多个预先指定的种子重复，例如 42、43、44。分别记录所有结果，避免挑选最佳种子。生成结果可能破坏左右对应关系，固定种子只能控制部分随机性。

**原生 LabUtopia** 的 Isaac Sim 5.1 安装、完整资产与采集入口见 [LAB.md](LAB.md)。在该环境运行 isaac_capture.py 后，以上评测命令改用 isaacdata/frames.jsonl 和独立输出目录。原生渲染尚未实测。两种后端的相机、器皿和光照不同，统计时分开。单模块调用见 [FS.md](FS.md) 与 [SEE.md](SEE.md)。

## 读结果

- 用浏览器打开输出目录中的 report.html。原始视差见 base、control、treated 下的 ID.npy。edited/ID/see.json 记录掩码内外的像素变化，可用于发现编辑失败或越界。
- see_vs_base、gray_vs_base、see_vs_gray 分别比较处理组与原图、填灰与原图、处理组与填灰。每个目录含逐帧 frames.csv 与汇总 summary.json。所有误差越低越好，delta 为前者减后者，负数表示改善。
- 主指标为左图透明区域 Bad-3，统计绝对视差误差大于 3 px 或预测非正、非有限的比例。同步检查背景和全图，防止局部改善以牺牲背景为代价。全图仅含有效真值范围。无效预测不会因被剔除而改善主指标。
- 真值 Z 为第一个表面到左相机的光轴距离（米）。仅取有限正值且右图投影在画内的像素，按 d = fx × baseline_m / Z 计算真值视差，单位像素。未剔除画内遮挡。两相机需平行、已校正、同内参同主点，深度和图像同分辨率。清单样例见 labdata/frames.jsonl。禁止使用逐帧归一化的灰度深度图。
- epe_px 是平均绝对视差误差。absrel 和 rmse_m 使用 Z = fx × baseline_m / d 转回米，分别表示平均绝对相对误差和深度均方根误差。三者仅统计两组预测共同有效的像素，paired 记录数量。没有共同有效像素的帧不参与这些辅助指标。
- 先在帧内平均，再对同一 scene 中的帧等权平均，最后场景等权平均。有多个场景时对场景配对差进行 5000 次 bootstrap，ci95 为百分位区间。场景少时区间不稳定。四个视角来自同一布置，不能据此声称跨场景提升。正式结论需要多个独立场景、更多材质和自动分割对照。

## 资源与许可

LabUtopia 作者 Rui Li 等，场景来源、CC BY-NC 4.0 许可和修改说明见 [LAB.md](LAB.md)。模型和第三方代码由安装脚本从上游下载，使用前请核对各自许可。该包不包含第三方权重。

## 可用数据来源

- [LabUtopia 三维资产](https://huggingface.co/datasets/Ruinwalker/LabUtopia-Dataset) 提供实验场景和仪器，可用于自行渲染。
- [FoundationStereo FSD](https://github.com/NVlabs/FoundationStereo#fsd-dataset) 提供左右图和真值视差，未列出透明区域标注。
- [SeeClear](https://github.com/YumengHe/SeeClear#dataset) 已提供推理权重，代码仓库尚未列出 SeeClear-396k 的下载地址。
- [ClearGrasp](https://sites.google.com/view/cleargrasp/data) 有透明物体分割及深度标注，可用于评估识别模块。使用前须另行确认具体任务所需的视图配对和标定。
