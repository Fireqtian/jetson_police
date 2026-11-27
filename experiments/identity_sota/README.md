# 单摄像头遮挡身份保持实验（2026-11-21）

项目提供命令行入口和人物身份分析网页中的三种跟踪模型：FDTA、CAMELTrack + KPR、BoT-SORT + OSNet（原版）。网页按可用状态选择模型，关闭行为解释以便先比较跟踪结果；历史任务仍按原模型显示。

## 已跑的完整流程

两段原始录像均完整解码、按源帧率顺序推理：室内 281 帧 / 30 FPS，室外 350 帧 / 25 FPS。无实时丢帧，无大模型文字猜测身份。

| 候选 | 检测与身份特征 | 关联 |
|---|---|---|
| 原实现逐帧对照 | TensorRT YOLOv8n + MSMT17 OSNet x1.0 | 原 BoT-SORT 与原离线拆分/合并/重叠规则 |
| FDTA | 完整官方 DanceTrack 权重，65,700,686 参数 | 官方 RuntimeTracker，object-max，miss_tolerance=30 |
| CAMELTrack + KPR | YOLO11x-pose，输入长边 1280；KPR SOLIDER Swin-Base，89,275,326 参数 | 官方 global CAMEL 权重，43,475,200 参数；阈值 0.5，gallery=50，max_wo_hits=150 |

FDTA 使用官方 PyTorch deformable attention 数学参考实现，因为此机缺少编译工具链。完整权重严格加载，不替换检测器、关联头或跟踪逻辑。参考算子推理较慢。

CAMEL 也严格加载全部关联权重。KPR 按官方 TrackLab 包装器加载：训练用身份分类器因推理类别数为 0 被排除；额外逐张量检查所有特征提取权重已准确加载。数据预处理、部件特征提取、跟踪管理沿用上游代码。官方默认包装器关闭 KPR 的关键点提示，但 CAMEL 仍使用独立的姿态关键点输入。

## 抽样检查结果

室内固定 8 帧共 30 次人物观测；室外固定 5 帧共 10 次观测。人工框在 `annotations/`，逐项匹配结果在 `results/2026-11-21.json`。身份标签只代表同一录像中的匿名人物。

先在每帧以 IoU≥0.5 做一对一匹配，优先最大化合格匹配数，再按 IoU 决定；随后在全体抽样帧中寻找统一的 GT→预测 ID 映射。未检测到、只有 ID?、或框不合格的观测均不计为一致。表中“一致观测”表示这一规则下沿用统一 ID 的观测数。

| 候选 | 室内一致观测 / 30 | 室内相邻有效抽样匹配换号 | 室外一致观测 / 10 | 室外相邻有效抽样匹配换号 |
|---|---:|---:|---:|---:|
| 原实现逐帧 | 13 | 6 | 4 | 3 |
| FDTA | 26 | 1 | 3 | 2 |
| CAMELTrack + KPR，1280 | 15 | 5 | 8 | 0 |
| CAMELTrack + KPR，1920（室内补充测试） | 15 | 7 | 未跑 | 未跑 |

这些是选定帧的框匹配与身份一致性检查，**不是全视频准确率、IDF1、HOTA 或标准 IDSW**。密集重叠会让框匹配本身有歧义；不能仅凭这些计数认定某一次真实的人物身份切换。没有逐帧 GT、完整误检标注或独立留出集。

初步结论：FDTA 是这段室内录像更值得继续验证的候选，CAMEL+KPR 在这段室外远景更好。目前没有一种配置稳定解决两种场景。室内 FDTA 有 13 个原始编号，其中 9 个只出现 1–4 帧；这些瞬时预测也全部保留在视频和原始 JSONL 中。没有为了减少编号而强行合并，也没有为报告隐藏误检。重叠严重的两个人仍有框重合和身份判断不确定的问题。

追加的 CAMEL 1920 测试只改变输入分辨率，其余权重、阈值和关联逻辑相同：室内一致观测仍为 15/30，原始编号增加至 18 个。提高分辨率没有解决该样本的身份断裂。此补充是在看到首轮结果后进行的探索测试，不能视为独立留出验证。

早先的旧版 10 FPS 结果与逐帧候选的处理频率不同，因此主要对照重新跑成源帧率。最早预览用普通 IoU 总和匹配，后改为优先合格匹配数，并对所有候选统一重算；最终以本报告和 JSON 为准。

推理耗时见各 `summary.json`，但模型加载、渲染统计范围和并发负载不同，不能用本轮墙钟时间做公平速度排名。

## 在已经准备好的 Jetson 上使用

在项目根目录运行，使用当前 Python 环境（也可用 `TRAFFIC_PYTHON` 指定 Jetson CUDA 环境），输出目录必须位于本实验的 `runs/` 内：

```bash
python3 experiments/identity_sota/run.py fdta /path/to/video.mp4 --output experiments/identity_sota/runs/my-fdta
python3 experiments/identity_sota/run.py camel /path/to/video.mp4 --output experiments/identity_sota/runs/my-camel
```

CAMEL 可加 `--imgsz 1920` 保留更多室内画面细节。`baseline` 可复跑原实现的逐帧对照。缓存、输出和临时文件写在本实验目录中。

网页入口复用上述完整权重和运行器，通过 `--tracks-only --reset-on-cut` 输出逐帧预测，由共同结果生成器渲染、编码、生成证据与可选解释。旧版的拆分/重连/遮挡过滤不作用于新模型。网页使用独立子进程，不把实验包注入网页服务；取消任务会停止整个推理进程组。源帧、原生编号和镜头编号保留在结果中。

每个候选输出 `tracks.jsonl`、`mot.txt`、`annotated.avi`、`summary.json`。原实现输出其已有格式。室内四路对照是 `runs/review-05-all/comparison.mp4`，室外三路对照是 `runs/review-06/comparison.mp4`，全部使用原始预测，无显示过滤；各面板 ID 独立编号，视频无音轨。

算法依赖源码位于 `external/`，Python 依赖包（含 Jetson ARM64 的 SciPy 二进制）已展开在 `deps/`。身份模型权重集中在项目根目录 `models/identity/`，人体检测 ONNX 位于 `models/people-yolov8n.onnx`；所用 OSNet、FDTA、CAMELTrack、KPR 和 YOLO 权重的文件名、来源及校验值见 `models/identity/manifest.json`。`requirements-fdta.txt` / `requirements-camel.txt` 记录依赖版本。运行仍需要兼容的 NVIDIA PyTorch、torchvision、CUDA、TensorRT、OpenCV 和 FFmpeg 环境；这些硬件运行时不适合从其他平台拷贝进项目。

评估与对照脚本分别为 `evaluate_sampled.py`、`render_review.py`。评估器已有稳定 ID、身份交换、漏检、缺帧、重复帧 5 项协议测试。

`cache/`、`runs/` 和大模型权重被 Git 忽略；第三方源码和依赖代码保留在项目目录中，并保留各自许可证。KPR 的 Hippocratic License 3.0 可能限制用途，部署前应确认具体用途符合许可证。

## 来源与适配范围

仓库和权重版本、文件大小见 `sources.json`、`sources-camel.json`、`source-kpr-camel.json`；传输按文件大小检查。

- [FDTA 官方仓库](https://github.com/Spongebobbbbbbbb/FDTA)，MIT。
- [CAMELTrack 官方仓库](https://github.com/TrackingLaboratory/CAMELTrack)，Apache-2.0。
- [CAMEL 所用 KPR 分支](https://github.com/victorjoos/keypoint_promptable_reidentification)，保留其 Hippocratic License 3.0；部署用途需遵守该许可证的适用范围。
- [YOLO11 官方权重](https://huggingface.co/Ultralytics/YOLO11)。

新增兼容代码只在本目录包装器中：FDTA 的参考注意力算子适配、CAMEL 根据 checkpoint 配置构建后严格加载，以及限定官方本地 checkpoint 路径的旧格式加载兼容。没有修改解包的上游算法来改变测试结果。
