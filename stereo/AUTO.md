# CV-002　只从左右 RGB 预测玻璃，再测距

## 复现

先在新目录按 README 安装 eval、lab、fs、see 四套环境。在 LAB.md 和 EXTRA.md 中按说明分别生成 labdata 与 extra 两套样本。模型权重不随包提供，请遵守各上游许可。

```bash
bash setup_seg.sh
.eval/bin/python stage_rgb.py labdata auto12
.eval/bin/python stage_rgb.py extra auto12
.seg/venv/bin/python segment.py auto12
.eval/bin/python auto_run.py auto12 42

# 下列两条仅为真值辅助对照，和上面的 RGB 主实验目录独立
.eval/bin/python run.py --manifest labdata/frames.jsonl --out runs/seed42 --seed 42
.eval/bin/python run.py --manifest extra/frames.jsonl --out runs/oracle8 --seed 42
.eval/bin/python score_rgb.py
```

## 输入与评分边界

- stage_rgb.py 从文件名严格匹配左右 RGB 图并检查色彩模式。推理阶段只有这 24 张 RGB 图和固定模型。预测清单仅包含帧号、两张原图和两张预测掩码路径。推理不读标定、真值标签、深度或评分清单。
- Trans4Trans 使用 [InSAI-Lab Trans10K-v2 权重](https://huggingface.co/InSAI-Lab/Trans4trans) 和匹配的 PVT-Tiny 配置，严格加载网络参数。未使用 SeeClear 示例默认的 Medium。每眼分别缩放到 512×512，对每个非背景类保留面积至少 1000 像素的连通域，作为 SAM 3 掩码提示。这里复用 SeeClear 的面积筛选，各连通域独立细化，未额外合并相邻提示。空预测指经过筛选后无可用提示。
- 使用 [SAM 3 权重](https://www.modelscope.cn/models/facebook/sam3) 和 SeeClear 自带的 sam3_mask_refine_single.py，掩码提示取最高预测 IoU 的候选，与初始掩码取并集再做开闭运算。因本机缺少 C 编译器，SAM 3 填洞所需的 8 邻域连通分量由 OpenCV CPU 计算。模型与参数仍使用原版。所有实例合并为每眼一个二值掩码，两组共用。空掩码保持原 RGB，两眼独立，漏检也计入总成绩。
- 为对齐所有组，主对比固定种子 42。三组输入使用同一个 FoundationStereo 检查点。两组辅助对照另行使用仿真真值掩码，属于已知轮廓的条件实验。旧版四帧报告是三个种子的平均值。
- score_rgb.py 在模型输出生成后才按文件名关联真值。masks.csv 每行是一只眼的一个阶段，IoU 为交集除以并集，召回率为真值中检出的比例，空掩码的精确率留空。depths.csv 每行是每帧每组的玻璃区或背景。只统计有深度真值且右目投影在画内的像素，基于固定相机参数将视差转到光轴深度，acc10 为深度绝对误差 ≤10 mm 的比例，mae、rmse 单位 mm，bad3 为视差误差超过 3 px 的比例，epe 单位 px。百分数取值 0–100。实测有效区域无无效预测。分割按 24 张图等权，测距按 12 对图等权。两张实验台和三种布置不是 12 个独立场景，不能外推至所有真实实验室。
