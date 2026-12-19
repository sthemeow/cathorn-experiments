# 实验接入

静态预览以 index.html 为入口。catalog.json 是实验目录，数据路径相对于入口。通过 HTTP 服务访问，页面不需要访问推理服务。每个实验使用单独的目录项。加入表格、图集或曲线无需修改页面。

- id 使用唯一编号。project、kind、title、date、scope 分别填写项目、类别、标题、日期与数据范围。summary 为一句话结论，description 补充证据和限制，notes 记录评测方法与参数。
- metrics 为指标列表，每项依次填写名称、单位、是否越大越好。rows 提供组别 name 和对应顺序的数值 values。metric 指定默认指标的下标，从 0 开始。当前横条按非负指标设计。
- 可选 series 记录曲线标题 title、单位 unit、横轴 labels 以及每组对应的一行数值 lines。参见 CV-001-S，它是 CV-001 的衍生分析。
- 可选 samples 给普通图集，每项用 name、image 和 note。无样本的条目仅显示结论、指标与可选曲线。只使用可信来源的本地文件。
- viewer 设为 stereo 才启用本次专用的 640 × 384 像素检查器。每帧 pairs 依次提供原图、填灰、种子 42 / 43 / 44 的左右图。blob 为 gzip 压缩后按 Base64 编码的 JSON 字符串，解压得到小端 float32 数组，按行存储左图光轴深度（米）、五组预测视差（像素）、左图掩码。fb 为像素焦距与基线米数的乘积。无效真值与右目投影出界点不计分。本样本集所有有效区域预测均为正、有限值。其他尺寸、不同模态或额外预测格式需适配查看器。
- 场景来自 Rui Li 等人的 [LabUtopia](https://github.com/Rui-li023/LabUtopia)，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。移植到 Mitsuba 后修改了摆放、光照、材质与背景。当前仅为静态预览，未接入内网权限、在线写入或任务调度。

## CV-002
当前默认页展示 12 对图的 RGB 主实验。仅有种子 42，每个像素文件依次存储真值 Z、原图预测、自动填灰预测、自动 SeeClear 预测与真值掩码。masks.csv 和 depths.csv 为逐图评价表，真值输入仅用于单独的对照。CV-001 为历史真值辅助实验。新增 lab_003 同样由 LabUtopia 资产移植，台面按原网格尺寸简化为长方体。Trans4Trans 使用 Tiny，保留各类面积至少 1000 像素的连通域，SAM 3 使用掩码提示细化。没有检出时原样保留对应视图。

## 杯口定位复核
viewer 取 rim，folder 为本实验相对目录。runs 按测量顺序保存 runs.csv 的行，scenes 用场景编号索引 scenes.csv 的行。assets 列出两张 CSV、左右 JPEG 和非空的 overlay 路径，均相对于站点根。测量与场景记录里的图像路径相对于 folder。打分按杯口中心三维误差严格小于 1 mm，可信判断和达标分别显示。

## 稠密双目物理上限证明与机械臂闭环选型（CV-007-T / CV-008 / CV-009）
viewer 取 servo，入口为 servo.html?experiment=CV-009、CV-008 或 CV-007-T，从 servo/data.json 读取理论推导方程与交互验算器、完整技术方案、Input/Output 与物理仿真建模参数、实验结论与局限边界、分工况拆解表、多模态传感器芯片级仿真成像对照以及全量逐样本记录与原始 CSV（build.py 在构建阶段逐表校验行数与数值完整性）。
