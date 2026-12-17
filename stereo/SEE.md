# SeeClear 双目预处理

依据 [SeeClear 论文](https://arxiv.org/abs/2603.19547) 和[官方推理代码](https://github.com/YumengHe/SeeClear/tree/f7508f28ace7d0219b365b2274ff3e6f47c9bc05)，在左右图上分别运行透明区域不透明化、掩码细化和合成。保留官方输出的原始像素尺寸。双目匹配由后续程序完成。

在本目录使用 Linux、NVIDIA GPU、uv、git 和 curl 执行以下命令。安装脚本下载[官方权重](https://huggingface.co/2bidoubi/SeeClear-weights)及 [CLIP 视觉编码器](https://huggingface.co/openai/clip-vit-large-patch14)，验证四个文件的 SHA-256。模型文件共约 7 GB，另需预留 PyTorch、CUDA 依赖和缓存空间。

```bash
bash setup_see.sh
.see/venv/bin/python see.py --manifest data/frames.jsonl --out run/edited --seed 42
```

每行 JSON 需含唯一的 `id`、`left`、`right`、`mask` 和 `mask_right`。路径相对于清单所在目录。两张掩码须与各自视图对齐，背景为 0，前景为 1 或 255。程序不读取深度、相机参数或另一视图作为生成条件。

- 每帧在 `run/edited/<id>/` 下生成 `left.png`、`right.png` 及 `see.json`。后者记录随机种子、原始掩码像素数及掩码内外实际发生 RGB 变化的像素数。重新运行会覆盖同名文件。
- 采用官方单图模式，快速预处理、512×512 局部图块、UniPC 10 步、引导系数 1。每个视图单独重置同一随机种子。多个物体共用一张二值掩码时作为一个整体处理。细化后的边缘可能超出原掩码，极小或空掩码可能直接保留原图，程序会提示未变化的图像。
- 使用给定掩码跳过自动分割。若使用真值掩码，结果只说明已知透明区域时的预处理效果。论文研究单目估深，本实验检验其向双目的迁移。相同种子无法保证双目纹理或几何一致，生成的细节也可能损害匹配。
- 使用 Python 3.11、PyTorch 2.5.1 的精简推理环境，与上游完整训练环境有差异。未调用上游单目估深器。
- 推理时把仅用于训练损失的 LPIPS 权重设为 0，避免额外下载 VGG。生成和合成流程仍调用上游实现。
