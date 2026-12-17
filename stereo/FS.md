# FoundationStereo 原图与编辑图推理

在 stereo 目录运行，依赖 uv、git、能访问 GitHub、PyPI 和 Google Drive 的网络，以及支持 CUDA 12.4 的 NVIDIA GPU。

```bash
./setup_fs.sh
.fs/venv/bin/python fs.py --manifest data/frames.jsonl --out run/base
.fs/venv/bin/python fs.py --manifest data/frames.jsonl --edited run/edited --out run/after
```

每行 JSON 对应一对已校正且大小相同的图像。程序用相对于清单的 left、right 路径读取原图；指定 --edited 时改读该目录下 ID/left.png 和 ID/right.png。每个输出 ID.npy 是与输入等高等宽的 float32 数组，以原图像素表示左图视差。场景、掩膜、深度和标定字段留给评估程序使用。推理只做边缘填充，并在保存前裁掉填充，不缩放图像。

脚本从 [NVlabs 官方代码](https://github.com/NVlabs/FoundationStereo/tree/6e8806816b533e4d13ddbb95ffa907b797060a62) 和官方 Google Drive 获取 ViT-Small 11-33-40 检查点。两处初始化修改用于离线推理：加载仓库内的 DINOv2，跳过另行下载 EdgeNeXt 初始化权重。随后严格加载完整的 FoundationStereo 权重。点云导出所用的 Open3D 延迟至调用导出时加载。使用模型配置中的 32 次迭代，两次实验须使用同一权重和设置。环境与模型保存在 .fs/，使用范围见上游 LICENSE。
