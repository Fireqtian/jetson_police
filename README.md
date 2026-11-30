# Traffic VLM Jetson

交通安全巡检 Web 应用和人物身份分析实验代码。项目代码托管在 [GitHub](https://github.com/Fireqtian/jetson_police)，但 GitHub 仓库不是可直接运行的整机镜像：Jetson 专用运行环境、模型权重、vLLM 服务和运行数据需要单独准备。

部署前请同时阅读 [HANDOFF.md](HANDOFF.md)，其中记录了功能限制、现场验证状态和模型许可信息。本项目仍是开发交接版，不代表已通过目标 Jetson 的完整生产验收。

## GitHub 包含和不包含什么

| 内容 | GitHub 中的状态 | 说明 |
|---|---|---|
| 项目 Python、前端和算法适配代码 | 包含 | 包括 `experiments/identity_sota/external/` 下的第三方算法源码及其许可证。 |
| `requirements.txt`、`requirements-jetson.txt` | 包含 | 是依赖清单，不包含已安装的 Python 包或 Jetson 专用 wheel 文件。Jetson 部署优先参考 `requirements-jetson.txt`。 |
| `experiments/identity_sota/requirements-camel.txt`、`requirements-fdta.txt` | 包含 | 身份分析实验的依赖清单。 |
| `requirements-jetson.lock` | 当前仓库不包含 | 本机安装脚本可生成锁定文件，但生成的锁和本机完整环境没有提交。迁移时应在目标设备重新解析、检查并保存实际版本。 |
| `experiments/identity_sota/deps/` | 不包含 | 本机展开的 Python wheel 依赖，约 706 MB，含平台相关二进制扩展。 |
| `models/` 中的权重和 TensorRT engine | 不包含 | 权重和 engine 被 `.gitignore` 排除；模型清单、来源和部分校验值在仓库中。 |
| Qwen 模型、vLLM Python 环境和启动服务 | 不包含 | 位于项目目录之外，需在目标机器单独迁移或安装。 |
| 虚拟环境、wheel 缓存、运行时配置、密钥、数据库、日志 | 不包含 | 不能靠 `git clone` 恢复。不要把密码、`app.env`、业务数据库或日志提交到 GitHub。 |

**特别说明：** `requirements.txt` 和 `requirements-jetson.txt` 本身在 GitHub 中；不在 GitHub 中的是它们安装出的环境、Jetson wheelhouse 和部分本地依赖。通用 `requirements.txt` 不能替代 Jetson 专用 GPU 栈。

## 当前服务器上的实际位置

以下是本项目当前服务器上的位置。迁移到另一台机器时，要把这些路径换成目标机路径。

| 组件 | 当前存储位置 | 备注 |
|---|---|---|
| 本 Git 工作副本 | `/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson` | GitHub `main` 对应的项目目录。 |
| Web Python 环境 | `/home/ad/SSD/qjw/traffic_vlm/.venv-traffic` | `start-web.sh` 使用此环境；不在项目目录中。 |
| 安装脚本和 wheelhouse | `/home/ad/SSD/qjw/traffic_vlm/setup-traffic.sh`、`/home/ad/SSD/qjw/wheels/` | 都不在 GitHub；安装脚本使用 Jetson/CUDA 兼容的包源。迁移时按目标 JetPack/CUDA 版本准备对应 wheel。 |
| 身份模型权重 | `/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson/models/identity/` | 权重不在 GitHub；身份权重文件名、来源和 SHA-256 见 `models/identity/manifest.json`。整个 `models/` 目录中的权重和 engine 约 2.3 GB。 |
| 其他检测模型权重 | `/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson/models/` | YOLO、X3D、RT-DETR 等权重/engine 也被忽略；来源清单为 `models/manifest.json`。 |
| 身份实验依赖 | `/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson/experiments/identity_sota/deps/` | 本地解包依赖；需与 Python 版本、CPU 架构和运行库匹配。 |
| Qwen3.5-4B-AWQ 权重 | `/home/ad/SSD/qjw/models/Qwen3.5-4B-AWQ/` | 当前目录约 5.7 GB，在项目外。旧版 `HANDOFF.md` 的约 8.8 GB 是较早记录，当前运行服务加载的是此 AWQ 目录。 |
| vLLM 安装包 | `/home/ad/SSD/qjw/.venv/lib/python3.10/site-packages/vllm/` | 当前版本 `0.20.0+cu126`。这是安装在独立虚拟环境里的 Python 包，不是项目内的源码仓库。 |
| vLLM 启动脚本和环境脚本 | `/home/ad/SSD/qjw/serve.sh`、`/home/ad/SSD/qjw/env.sh` | 不在项目 Git 中；脚本设置 CUDA 12.6 环境并启动 OpenAI 兼容 API。 |
| vLLM systemd 服务 | `/etc/systemd/system/qjw-vllm.service` | 当前服务名 `qjw-vllm.service`，监听 `127.0.0.1:8000`。服务单元及其启动脚本需要在目标设备重建并调整路径。 |
| Web 运行数据和部署配置 | `/home/ad/SSD/qjw/traffic_vlm/runtime/` | 包含 Web 启停脚本、配置、日志、状态、数据库和密钥；不在 GitHub。只迁移确实需要的数据，目标机重新创建密钥和环境配置。 |
| CUDA Toolkit | `/usr/local/cuda-12.6/` | 系统级运行库，不属于项目；必须匹配目标 JetPack、驱动和 PyTorch/vLLM 构建。 |

当前 vLLM 服务由 systemd 独立运行，命令加载 `/home/ad/SSD/qjw/models/Qwen3.5-4B-AWQ`，以 `qwen3.5-4b` 名称提供服务。Web 启停脚本不会安装、启动或停止这个 vLLM 服务。

## 迁移到另一台兼容的 Jetson

### 1. 克隆项目

```bash
git clone https://github.com/Fireqtian/jetson_police.git
cd jetson_police
git checkout main
```

### 2. 准备目标设备运行环境

先确认目标机的 JetPack、CUDA、驱动和 Python 版本，再按照设备支持情况安装 `requirements-jetson.txt`。其中 PyTorch、torchvision、ONNX Runtime GPU 和 TensorRT 依赖平台专用构建；不要直接把另一台机器的虚拟环境整个复制过来，也不要用通用 `requirements.txt` 覆盖 NVIDIA 环境。

本机的 `/home/ad/SSD/qjw/traffic_vlm/setup-traffic.sh` 和 `/home/ad/SSD/qjw/wheels/` 没有上传到 GitHub。迁移时可复用安装流程，但需要准备目标 JetPack/CUDA 对应的 wheelhouse 和软件源。安装完成后在目标机保存锁定结果，并检查 CUDA、OpenCV、FFmpeg 和 TensorRT/ONNX Runtime GPU 是否可用。

### 3. 单独迁移项目模型权重

从源服务器把未跟踪的模型资产复制到克隆目录，下面以 `rsync` 为例：

```bash
rsync -aP SOURCE:/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson/models/ ./models/
```

`SOURCE` 替换为源服务器 SSH 主机名。此目录约 2.3 GB，包含身份分析、刀具/人员检测和动作识别使用的权重或 engine；GitHub 中只有部分模型配置、来源清单和 manifest。复制后按 `models/manifest.json` 与 `models/identity/manifest.json` 中的 SHA-256 核验文件。TensorRT engine 与 Jetson 硬件和 TensorRT 版本相关，跨设备时应优先在目标机从对应 ONNX 模型重建。

### 4. 准备身份分析实验依赖

`experiments/identity_sota/deps/` 不在 GitHub。若目标机和源机的 Python 版本、ARM64 架构及系统运行库完全匹配，可复制该目录：

```bash
rsync -aP SOURCE:/home/ad/SSD/qjw/traffic_vlm/work/traffic-vlm-jetson/experiments/identity_sota/deps/ experiments/identity_sota/deps/
```

否则，准备与目标 Python/ARM64 环境匹配的 wheel 文件放入 `experiments/identity_sota/cache/wheels/`，再运行：

```bash
python3 experiments/identity_sota/prepare_deps.py
```

包版本参考 `experiments/identity_sota/requirements-camel.txt` 和 `requirements-fdta.txt`。wheel 缓存也不在 GitHub；`prepare_deps.py` 只负责将已准备好的 wheel 解包，不会下载依赖。

### 5. 在目标机单独安装并启动 vLLM

vLLM 不属于本项目依赖，也没有放进项目的 `requirements-jetson.txt`。应在目标设备上建立独立 venv，并安装与目标 JetPack/CUDA、Python 和 GPU 相匹配的 vLLM 构建。当前源机使用 `vllm 0.20.0+cu126`；该版本和构建不保证适用于不同 JetPack 的目标设备。

迁移 Qwen 权重到目标机的模型目录，例如：

```bash
rsync -aP SOURCE:/home/ad/SSD/qjw/models/Qwen3.5-4B-AWQ/ /srv/qjw-vllm/models/Qwen3.5-4B-AWQ/
```

目标机还要按其目录结构重建 `serve.sh`、`env.sh` 和 systemd 服务。当前 `serve.sh` 的关键参数是：模型目录 `Qwen3.5-4B-AWQ`、服务名 `qwen3.5-4b`、监听 `127.0.0.1:8000`、上下文长度 8192；完整参数还包括显存、并发、图像/视频输入和 CUDA graph 设置。迁移时应根据目标显存和 vLLM 版本复核这些参数，不要把当前机的绝对路径原样照搬。

当前启动脚本假定 vLLM 根目录同时包含 `.venv/`、`serve.sh`、`env.sh` 和 `models/Qwen3.5-4B-AWQ/`。目标机可采用相同布局，例如 `/srv/qjw-vllm/`；把兼容的 vLLM 安装到 `/srv/qjw-vllm/.venv/`，把模型放到 `/srv/qjw-vllm/models/Qwen3.5-4B-AWQ/`，再复制并调整源机的 `serve.sh`、`env.sh`。这两个脚本和当前 systemd 单元不在 GitHub；重建 systemd 单元时更新 `ExecStart`、健康检查脚本路径、服务用户和文件权限。先以前台方式启动并验证，再启用 systemd 自启动。

启动 vLLM 后先确认 `http://127.0.0.1:8000/health` 和 `/v1/models` 可访问，且模型 ID 是 `qwen3.5-4b`，再启动 Web。

### 6. 配置并启动 Web

项目通过 OpenAI 兼容接口调用 vLLM：

```bash
export VLM_ENABLED=1
export VLM_BACKEND=vllm_http
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export VLM_MODEL=qwen3.5-4b
```

当前客户端只接受 loopback 地址；按现有设计，Web 与 vLLM 应运行在同一台设备。若要分开部署，需先设计受控的本机代理/隧道并调整客户端的 loopback 限制和网络安全策略。

用目标设备的 Python 环境启动项目：

```bash
TRAFFIC_PYTHON=/path/to/target/python ./run.sh
```

生产部署还需在目标机创建运行时配置和管理员密钥。当前 `/home/ad/SSD/qjw/traffic_vlm/runtime/config/app.env`、`runtime/secrets/admin.pass`、数据库和运行数据都不在 GitHub；不要将它们直接提交。`runtime/bin/start-web.sh` 等启停脚本也在项目目录外，迁移时需按新路径重新创建或改用自己的服务管理方式。

## 迁移检查清单

- GitHub 克隆后，源码可见；忽略的模型、依赖、运行时目录不会自动出现。
- 项目模型文件齐全，并通过 manifest 中的校验值；目标设备专用 TensorRT engine 已重建或确认兼容。
- Jetson Python 环境中的 CUDA、PyTorch、torchvision、OpenCV、FFmpeg 和 TensorRT/ONNX Runtime GPU 能正常工作。
- vLLM 是独立服务，模型已加载，监听地址/端口与项目配置一致，`/v1/models` 返回 `qwen3.5-4b`。
- Web 的 `VLM_BASE_URL`、数据目录、数据库和管理员密钥已在目标机单独配置。
- 先完成刀具检测、身份分析和 VLM 描述的逐项验证，再接入真实业务流。

## 许可提示

第三方算法源码和模型遵循各自许可。KPR 使用 Hippocratic License 3.0，YOLO/Ultralytics 相关组件或权重涉及 AGPL 条款；部署和再分发前应核对 `experiments/identity_sota/external/` 中的许可证及模型 manifest。
