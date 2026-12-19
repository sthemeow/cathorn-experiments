# Cathorn Experiments

本仓库以 main 为 Dashboard 源码与实验脚本的发布基准。浏览器读取静态目录，不需要 GPU 或 Python 后端。实验数据、模型权重和生成结果单独存储。

- [Dashboard 数据格式](dashboard/README.md) 支持表格、曲线、图集、双目像素检查及机械臂闭环选型检查器。
- [机械臂 &lt;1 mm 闭环引导与路线 A/B/C 硬件物理仿真](glass6d/README.md) 归档 CV-008 与 CV-009 的多模态光学、芯片级退化与 6 轴机械臂闭环测试脚本。
- [RGB 端到端实验](stereo/AUTO.md) 使用预测掩码。仿真真值只参与评分和单独的已知轮廓对照。
- [已知轮廓对照](stereo/README.md) 与 [额外实验台](stereo/EXTRA.md) 说明场景与相机参数。

## 从 main 构建

准备已审核的内部数据目录，其中包含 catalog.json 与其所有引用资源。请只使用可信数据。使用 Python 3.11 及以上，在干净的 main 检出中运行以下命令。输出目录必须尚不存在。

```bash
git pull --ff-only origin main
python3 scripts/build.py /path/to/private-data dist
python3 -m http.server 8080 --directory dist --bind 127.0.0.1
# 另一终端核对提交号和每份文件的 SHA-256
python3 scripts/verify.py dist http://127.0.0.1:8080
```

只发布 dist 的内容。发布端应在 main 更新时构建独立版本目录，验证后原子切换静态根目录，保留上个版本用于回退。通过 scripts/verify.py dist 加目标站点地址核对线上内容。release.json 包含提交号和资源校验和。不要将仓库根目录暴露为站点。

## 重新生成内部实验目录

按 stereo/AUTO.md 完成推理，另对 labdata 运行对照种子 43、44，分别使用 runs/seed43 和 runs/seed44。回到仓库根目录，按顺序运行下列命令。两步会重建这三条实验记录，请使用独立的工作目录。

```bash
stereo/.eval/bin/python scripts/build_dashboard.py
stereo/.eval/bin/python scripts/publish_auto.py
python3 scripts/build.py dashboard dist
```

两个数据转换脚本只写本地文件。渲染与推理依赖上游开源仓库、各自许可与预训练模型，环境安装脚本校验下载的检查点。场景修改与许可见 stereo/LAB.md 和 stereo/EXTRA.md。

### 内部静态主机

Linux 上可用专用检出运行 `bash scripts/sync-main.sh /path/to/private-data /path/to/site`，将静态根指向 `/path/to/site/current`。脚本获取 origin/main，在临时 worktree 构建，内容变化时原子切换 current。构建失败保留上一版。可以由主机已有的部署触发器或定时任务调用。只在已审核的受信任 main 上运行，使用非特权发布账户。数据目录需与服务目录分离。脚本不配置域名、访问控制或触发器。
