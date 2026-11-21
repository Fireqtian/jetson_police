# Jetson 交通平台：刀具 / 打架检测开发交接

交付日期：2026-10-18。**这是可继续开发的工程交接版，不是已通过 Jetson 现场验收的生产版。**

## 本机 Jetson 部署改造

本工作副本位于 `/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson`，原始校验副本保持不变。Qwen 调用已改为 loopback vLLM SSE：`VLM_BACKEND=vllm_http`、`VLM_BASE_URL=http://127.0.0.1:8000/v1`、`VLM_MODEL=qwen3.5-4b`，最多 8 张 JPEG；Web 停止或取消请求不会停止独立 vLLM。

检测环境独立位于 `/home/ad/SSD/qjw/traffic_vlm/.venv-traffic`，运行数据和新数据库位于 `/home/ad/SSD/qjw/traffic_vlm/runtime`。使用 `requirements-jetson.txt` 和上层 `setup-traffic.sh` 安装，不得用遗留 requirements 覆盖现有 vLLM 环境。trained-u8 必须实际获得 ONNX Runtime `CUDAExecutionProvider`，禁止静默回退 CPU。

安全首启默认刀具单场景、`trained-u8`、切片开启、描述关闭；依次验证刀具、people+X3D fight、vLLM 描述后再启用更多选项。Web 使用 `runtime/bin/start-web.sh`/`stop-web.sh`，只监听 `127.0.0.1:8002`，管理员初始密码在 mode 0600 的 `runtime/secrets/admin.pass` 中。

## 1. 交付文件与范围

- `traffic-vlm-jetson-handoff-20261018.tar.gz`：一个顶层 `traffic-vlm-jetson/` 目录，包含后端、前端本地 vendor、启动/诊断/逐帧推理/训练导出脚本、小模型及来源记录。
- 本文：独立交接说明；压缩包内也提供 `HANDOFF.md`。
- `traffic-vlm-jetson-handoff-20261018.sha256`：压缩包和独立说明的 SHA256。
- 包内 `FILES.sha256`：除该校验文件自身外的逐文件校验。
- 包内 `handoff-evidence/`：开发验证摘要，不含真实业务数据库、账号或完整视频。

**不包含**：约 8.8GB 的 Qwen3.5-4B 权重、x86_64 `.vendor`、虚拟环境、原项目数据库、上传视频/截图/样本、训练数据集、浏览器登录状态、密钥。请复用 Jetson 已有的本地 Qwen 权重和合适的 ARM64 环境，不要把服务器环境直接复制到 Jetson。

原始 `traffic-vlm-v6-fixed3-20260722.tar.gz` 未覆盖；SHA256 为 `bec6c6757d68c018f700531778fe18fccac14290f3885da4a363150923b115f2`。`archive-provenance.json` 是原始解包来源记录，不是修改后文件校验，后者以 `FILES.sha256` 为准。

## 2. 已集成内容

### 新的逐帧安全巡检

- 本地视频由浏览器逐帧解码，通过 WebSocket 发 JPEG；不是先上传整段视频再离线分析。也有浏览器摄像头和已注册网络源入口。
- 当前帧经过刀具检测 / 人体检测与动作识别，再把**该帧和该帧框**一起返回；只输出刀具、疑似打架红框，不输出正常人的背景框。
- 刀具口径是**任何可见刀具**，包括厨房用刀、未被拿起的刀；不作“管制刀具”法律认定。刀具检测不以先检出人为前提。
- 全图加重叠原分辨率切片提高小目标覆盖；弱刀具候选通常要求两次近期支持，分数 ≥0.7 可立即通过。此规则能减少瞬时误报，但可能漏掉短暂、模糊的小刀。
- 打架使用人体框、过去时间窗的 X3D 动作识别，以及人员组合/单人区域复判；历史只包含当前和过去帧。匿名短期 ID 不是人脸识别或跨摄像头身份追踪。
- 浏览器绘出红框后回传 `painted(seq, epoch)`，才允许排队调用本地大模型描述；无红框不自动调用。描述异步返回，不阻塞画框。
- 最近一次增强给描述模型提供过去的概览帧与当前事件局部放大图；局部图明确是同帧放大，不是独立时序证据。该增强晚于完整浏览器回归，仍需现场复测。
- 输入队列有界，过载时保留最新帧并显示丢帧计数。**逐帧输入不等于算力不足时仍检测每一原始帧**。结果显示队列过载会停止，避免把未显示结果假装为已显示。
- 事件与描述接入原任务/事件持久化体系，保留原平台业务入口。

### 原系统与前端修正

包括数据库连接关闭与 WAL 初始化、取消状态竞争、有界分析队列、运行中任务删除保护、仅清理应用拥有的上传文件、敏感媒体登录校验、同源写请求约束、模型错误不伪装正常、任务切换旧响应覆盖、登录后页面跳回、末帧显示时序、手机侧栏和停止按钮遮挡等修正。大屏改用实际统计，不再用固定装饰数据冒充趋势。

这些是已处理项目，不代表原系统全部功能已经完成无缺陷验收。

## 3. Jetson 环境准备

目标为 Orin 系列；现有代码/旧压缩包不能确定具体型号、内存和 JetPack。**实际测试机是 A800 x86_64，不是 Orin。**

### 必要依赖

| 层 | 要求 |
| --- | --- |
| Python | 3.10 或兼容的更高版本；复用设备已验证环境 |
| Web | fastapi、uvicorn、websockets、python-multipart、httpx、APScheduler 3.x |
| 图像 | 兼容的 NumPy、Pillow、OpenCV；有需要时验证 FFmpeg/GStreamer 解码能力 |
| CUDA | 与设备 JetPack/CUDA 匹配的 PyTorch、torchvision |
| ONNX | 与 ARM64、Python、CUDA/cuDNN 匹配的 ONNX Runtime CUDA 构建，必须有 `CUDAExecutionProvider` |
| VLM 服务 | 本机独立 vLLM OpenAI 兼容 API；Web 仅需 httpx，不在进程内加载 Qwen |
| 动作识别 | pytorchvideo、fvcore、iopath、yacs、portalocker、termcolor 及其兼容依赖 |
| 可选训练/导出 | Ultralytics、onnx；普通运行不需要训练工具链 |

`requirements.txt` 是原项目遗留 Web 依赖清单，**不是完整或已锁定的 Jetson 安装方案**。本机使用 `requirements-jetson.txt` 和独立 `.venv-traffic`，不得覆盖现有 vLLM 的 torch/torchvision/OpenCV/NumPy。

服务器参考环境：Python 3.10、torch 2.8.0+cu128、transformers 5.16.0.dev0、Ultralytics 8.4.46（训练/导出）。这些不是 Jetson 可直接照搬的安装版本。

Qwen 由独立的 AWQ vLLM 服务常驻 GPU；Web 通过 SSE 请求，不管理其进程或权重。刀具/人体使用 ONNX Runtime CUDA，打架与可选 RT-DETR 使用 PyTorch CUDA；没有 CPU 自动回退或 TensorRT 执行器。

## 4. 首次启动

### 校验与解压

在接收文件所在目录执行；若已有同名工程目录，请改用空目录，避免覆盖旧部署。

```bash
sha256sum -c traffic-vlm-jetson-handoff-20261018.sha256
mkdir traffic-vlm-handoff-check
tar -xzf traffic-vlm-jetson-handoff-20261018.tar.gz -C traffic-vlm-handoff-check
cd traffic-vlm-handoff-check/traffic-vlm-jetson
sha256sum -c FILES.sha256
```

### 先验证检测，再启用描述

本机已隔离运行目录和 SQLite 空库；SQLite 仍必须位于本地 ext4，不能放 NFS/CIFS/SMB。管理员密码由部署脚本生成并存入 mode 0600 的 secrets 文件。

```bash
cd /home/ad/SSD/qjw/traffic_vlm
./setup-traffic.sh
sudo -u ad -H runtime/bin/diagnose.sh
sudo -u ad -H runtime/bin/start-web.sh
```

访问本机 `http://127.0.0.1:8002`。Web 固定单 worker、只监听 loopback；当前设计只允许一路安全巡检。初验使用刀具单场景、trained-u8、切片开启、描述关闭，确认 `CUDAExecutionProvider` 和实际逐帧输出后再开启 fight。

vLLM 必须先在 `127.0.0.1:8000` 健康运行，并允许每请求最多 8 张图。确认多图实际生成后，将 `runtime/config/app.env` 的 `VLM_ENABLED` 改为 `1`，重启 Web，再在巡检页打开描述。`VLM_TIMEOUT` 覆盖排队和 SSE 生成；状态接口和 `diagnose.py` 不执行生成，健康状态不能代替真实描述验收。

### 逐帧命令行复现

在工程目录执行；输出目录必须不存在或为空。

```bash
"$TRAFFIC_PYTHON" scripts/stream_video.py /path/to/video.mp4 \
  --output /data/traffic-stream-check \
  --scenarios knife \
  --knife-model trained-u8 \
  --knife-confidence 0.25 \
  --max-frames 60 \
  --as-fast-as-possible
```

默认顺序解码，`--as-fast-as-possible` 仅取消按源时间节拍等待，不做整段预分析。增加 `fight` 可联合检测；增加 `--describe` 可验证本地描述。命令行先写出标注帧再描述，不涉及浏览器显示确认。输出包括 `frames.jsonl`、`descriptions.jsonl`、`annotated.avi`、事件截图和 `summary.json`。

注意 Web 默认刀具模型为 `rtdetr`，CLI 默认是旧 `yolo`；复现新模型时务必显式选择 `trained-u8`。默认值不同不是新模型已在所有入口替换的意思。

## 5. 模型文件及许可注意事项

| 文件/目录 | 用途与状态 |
| --- | --- |
| `knife-rtdetr/` | Web 默认候选；刀具类别为 5，PyTorch FP16；权重约 172MB；仍存在误报和耗时问题 |
| `knife-onnx/model.onnx` | 旧四分类 YOLO 比较候选，只读取 knife 类；手/纹身误报明显 |
| `people-yolov8n.onnx` | COCO 人体候选，支持动作区域定位 |
| `fight-x3d/model.safetensors` | X3D-M 两分类动作权重；16 帧，已转换为 safetensors；附 conversion.json；不附原始 model.pt |
| `knife-yolov8n/` | 本轮训练的一类刀具模型；FP16 动态批 ONNX、训练权重和导出记录 |
| `knife-yolov8n-u8/` | 同一刀具模型，UINT8 RGB NCHW 输入，归一化放到 GPU；ONNX 输出仍为 FP16 |
| `yolov8n-base/` | 原始初始化权重与来源，供后续训练使用 |

完整 SHA256、来源 revision、类别及输入输出信息见 `models/manifest.json`、`export.json` 和包内校验清单。manifest 的部分 `status/runtime_validation` 是获取/导出时历史记录，不能用作最新验收结论；该文件还保留未打包的 X3D 原始 `.pt` 来源记录。

模型许可没有被本交付统一“洗成可商用”：YOLO 涉及 AGPL；旧刀具模型模型卡与嵌入元数据许可冲突；X3D 模型 MIT 元数据与研究/非商用说明冲突；RT-DETR 声明 Apache-2.0，但微调数据来源未完整核验。仅作内部研发交接，商用/再分发前由接手方复核权利和许可义务。

## 6. 已有验证结果及边界

### 真实运行记录

- 完整浏览器基本链路：逐帧发送、同帧红框、绘制确认后本地描述、结果持久化已跑通；未用整段上传冒充流式。
- 一个雨伞负例修正后实际处理 171 帧、0 红框，本地模型生成次数未增加。**一个负例通过不代表普遍低误报。**
- 已做数据源/任务/取消/媒体鉴权基础检查、播放、旧响应隔离、实际大屏统计和移动端操作检查；不是所有业务组合的回归覆盖。
- 本地 Qwen 在 A800 测得一次冷调用约 53.2 秒、热文本调用约 1.25 秒；不是红框多图描述的通用耗时，更不是 Orin 指标。
- 新 `trained-u8` 在 A800、2732×1440 开发视频、每帧全图加切片共 19 视图、关闭描述的 60 帧 CLI 实测：包含 AVI 写出的吞吐约 **11.70 FPS**，检测处理 p95 约 **57.34ms**。43 帧有红框只是输出统计，**不是准确率/召回率**。
- 该加速使用同帧切片固定填充批次，避免动态尾批形状反复变化，再把 UINT8→FP16/除255预处理放到 GPU；不是跨未来帧批处理。

训练：SOHAS 镜像共 5859 张原始图，按来源组重新切分，加入少量人工审阅的开发困难样本；45 轮 YOLOv8n 微调。选中模型的开发验证 precision≈0.966、recall≈0.795、mAP50≈0.926、mAP50-95≈0.560。镜像 revision 为 `85ecedd76df6a6162f9ae8ff30843bb8ef79489a`，仓库 `shravya11/weapon-detection-dataset`。镜像声明 CC BY 4.0，原始第三方素材权利仍需复核。训练数据未打包；开发参考视频不能当独立测试集。

已另行保留室外切菠萝等独立来源候选及小目标降采样研究，但**新模型的完整独立室外评估尚未完成**。低清/遮挡的小刀、刀具与手机/工具/纹身混淆、打架旁观者误框和动作覆盖不足仍是接手重点。

### 本次没有完成或保证的事项

- 未实测 Orin 的内存、FPS、温度、功耗、长时间稳定性；没有承诺 25/30FPS 全帧检测。
- 没有保证“所有很小的刀都能框到”，低于成像细节极限无法可靠识别。
- TensorRT、量化、硬件解码自动适配、多路 7×24 并发、MiniCPM 比较均未完成。
- RTSP 断流重连/过载/所有取消边界及旧业务完整回归尚未穷尽；底层 OpenCV 原生调用仍可能阻塞。
- 新安全巡检虽接入事件持久化，但原复核、通知、底库、上报等全部联动组合仍需逐项验收。
- 旧交通小模型通路仍保留 `YOLO_API_URL` 本机 HTTP 适配器；本包未包含其外部服务。新刀具/打架模型和本地 Qwen 不依赖它；旧交通功能须确认原服务或另行验证 VLM 路线，不能直接声称完全自包含。
- 地图、Webhook、应急外部服务按原配置能力保留，默认不提供外部凭证。自动巡检“红框后描述”规则不限制用户主动发起的独立问答功能。

## 7. 接手建议顺序

1. 备份原部署与数据库，在新目录/新端口/本地空库试运行；不要直接覆盖业务库。旧库迁移前停服并备份数据库及相关媒体，先用副本验证；不要在运行中的 WAL 数据库上只复制主文件。
2. 记录具体 Orin 型号、RAM、JetPack/L4T、CUDA/cuDNN、torch/torchvision、ORT providers、解码后端。`scripts/diagnose.py` 可提供部分信息；另外检查 `onnxruntime.get_available_providers()` 是否包含 CUDA。
3. 按“Web→刀具→打架→切片→本地描述”逐层验证；监测 `tegrastats`。先复用已工作的 Qwen 环境，缺什么补什么，不重装整套 GPU 栈。
4. 用有授权的现场室外视频标注刀框、打架时间段和参与者框；覆盖手机、雨伞、厨具、运动/拥抱、旁观者等负例。按原始视频/地点拆分训练验证，报告小目标召回、误报/小时、事件漏报和端到端延迟，不能只报告红框数。
5. 比较 RT-DETR 与 `trained-u8` 的效果/内存/延迟，再决定默认模型。若做 TensorRT，需实际新增运行适配、输出解码/哈希校验和精度回归；当前代码不会自动使用它。
6. 复测最后的事件 ROI 描述增强、前端停止/末帧、断网重连、源关闭、任务快速切换、复核/上报/导出/保留清理。性能改动不得破坏“同帧画框、先显示后描述、只使用过去信息”。

## 8. 代码导航与证据位置

- `stream_api.py`：会话、WebSocket、帧接收、显示确认、事件入库。
- `streaming.py`：因果时序、动作门控、事件去重、描述队列/ROI。
- `stream_models.py`：模型完整性校验、切片/批次/坐标反变换/NMS/X3D。
- `local_vlm.py` / `vlm.py`：loopback vLLM SSE、超时/取消、分类/描述调用。
- `static/stream.js`：安全巡检界面、逐帧传输、同帧渲染与确认。
- `app.py` / `db.py` / `worker.py` / `video.py`：旧系统入口、数据库、作业队列、视频源。
- `scripts/prepare_knife_data.py` / `train_knife.py` / `export_knife.py`：训练和导出入口，先阅读参数；临时训练数据路径不会在 Jetson 自动存在。

服务器完整开发证据保留在 `/groups/g900403/home/share/qjw/project/data/experiments/`，主要目录：

- `stream-browser-stable-mM5QHgSr`：浏览器流式链路与负例。
- `ui-mobile-controls-i6l47bEk`：业务基础检查和手机界面。
- `knife-gpu-preprocess-XGW1BHVp`：最新 A800 60 帧性能与原始逐帧日志。
- `knife-training-WPrwgZnY`：训练、来源和修复审计。
- `outdoor-holdout-nEvj5tVi`：冻结的室外候选清单与参考标注。

上述绝对路径只是服务器证据索引，不是 Jetson 运行依赖。交接以代码、模型、可复现启动方法及明确未完成项为准，不以“全部优化完成”作为结论。
