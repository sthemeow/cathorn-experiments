# LabUtopia 新台面及两套布置

使用 [Rui Li 等人的 lab_003 场景](https://github.com/Rui-li023/LabUtopia/blob/8df72784265c375a327ffa3f0a0cf8c676f229a7/assets/chemistry_lab/lab_003/lab_003.usd)。资产遵循 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。沿用 LAB.md 的静态 Mitsuba 渲染方法。

原 lab_001 的 /World/table/surface/mesh 有 1,045 个顶点，约 2.34 × 2.64 米，高约 0.773 米。lab_003 同路径有 8 个顶点，约 1.50 × 4.50 米，高约 0.71 米。脚本读取并检查后者的世界坐标，用等尺寸、等位置、平面法线的长方体表征台面。重新设计材质、照明、背景板和相机，直接读取 lab_003 的玻璃器皿网格并将其平移到台面上。未模拟台下柜体、其他实验装置、液体或机器人。

- A 使用浅色台面和暖色竖纹背景，放置 beaker_5 与 conical_bottle04。相机水平半径 0.582 米，方位角 −32°、−13°、7°、26°。
- B 使用深色带线台面和青色网格背景，放置 conical_bottle01、beaker_4、conical_bottle03、beaker_2。水平半径 0.705 米，方位角 −29°、−9°、14°、33°。

两种布置共用一个物理台面，多个条件同时改变，仅用于比较方法在不同布置下的表现。四个视角之间也有相关性。新数据共 8 对 640 × 384 图，左右相机间距 55 mm，焦距 650 px，每像素 96 个样本。左右掩码和左图第一表面光轴深度由仿真得到，仅用于评分和明确标记的真值辅助对照。默认配置下，左图玻璃像素按深度投影到右图后，99.476% 至 99.699% 落在右图玻璃区域。该检查只验证双目标注的几何关系。

在 stereo 目录运行以下命令。重跑会覆盖 extra 同名样本。

```bash
bash setup_extra.sh
.lab/venv/bin/python extra_lab.py
.lab/venv/bin/python lab_check.py extra
```
