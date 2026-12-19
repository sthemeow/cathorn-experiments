# Dahua-Glass6D 与路线 A / B / C 硬件闭环物理仿真基准（CV-008 / CV-009）

本目录归档 **CV-007-T（掩码填灰/生成 + 稠密双目深度 5–15 mm 物理天花板数学推导与像素级重验）**、**CV-008（三层闭环架构与 6 工况 × 57 组物理光追仿真）** 与 **CV-009（路线 A / B / C 传感器芯片级退化与 6 轴 UR5e 机械臂闭环硬碰硬精度仿真对照）** 的完整源码：

- `verify_dense_ceiling_theory.py` — **CV-007-T** 理论方程像素级核验与出图脚本（直接读取 `CV-001` `v0..v3.json`、`CV-001-S` 三种子阵列与 `CV-007` 168 对受控掩码表，验证弦-弧塌陷律 `κ ≈ 0.70`、偏置-方差正交分解及无参双曲传播定律 `R² = 0.9992`）。

- `vessels.py` — 实验室玻璃器皿参数化三维网格构建（标准烧杯、250 mL 锥形瓶、150 mL 细颈容量瓶、100 mL 量筒及毛细弯月面网格）。
- `solver.py` — `DahuaGlass6DSolver` 八自由度（三维位置、轴向、360° 倒嘴偏航角、半径缩放 `sr`、台面接触高度缩放 `sh`）多视角切向相干边缘几何求解器。
- `refracto_mat.py` — 预设实验室折射台垫双目平面单应性背景相消与侧翼实时自标定模块。
- `mitsuba_lab.py` / `run_benchmark.py` — **CV-008** 的 6 类工况 × 57 组物理光线追踪仿真与 4 种光学成像模态（被动 RGB、单应性折射差分、Stokes 偏振 DoLP、8–14 μm 长波红外 LWIR）同台评估脚本。
- `hw_sim_testbed.py` / `run_routes_abc_benchmark.py` — **CV-009** 高拟真硬件与机械臂闭环测试台：注入玻璃吹制非对称谐波形变（`m=2, 3` 椭圆/三叶形变、鞍形口沿、倒嘴扭偏、壁厚偏心）、Mitsuba 3 `thinlens` 入瞳景深离焦（`F/3.2` 可见光 vs `F/1.0` 锗镜头）、镜头畸变/色差/标定残差与 CMOS 高光溢出、原生芯片马赛克噪声（Sony IMX250LQR 5MP Bayer vs Sony IMX250MZR 5MP 微偏振阵列 vs 640×512 12 μm 50 mK LWIR + ±24° NA 同轴光谱共焦探头）以及 6 轴 UR5e 名义/真实 DH 运动学闭环重渲染视觉伺服。

## 复现运行

在安装有 Python 3.11+、`mitsuba>=3.9`（支持 `llvm_ad_rgb` 与 `llvm_ad_mono_polarized`）、`opencv-contrib-python`（含 `CharucoDetector`）、`trimesh`、`scipy`、`matplotlib` 的环境中执行：

```bash
# 复现 CV-008（6 工况 × 57 组 + 4 模态信噪比）
python3 glass6d/run_benchmark.py

# 复现 CV-009（24 组非对称形变压力场景 × 5 套硬件闭环 + 2 组物理极限扫描）
python3 glass6d/run_routes_abc_benchmark.py --shard all
```
