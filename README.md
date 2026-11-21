# Jetson 安全巡检开发交接版

2026-10-18：原交通平台集成刀具 / 疑似打架逐帧检测，以及显示红框后通过本机 vLLM 的 Qwen3.5-4B 描述。

**请先阅读 HANDOFF.md**：完整部署步骤、依赖、模型许可、验证记录和待办事项均在该文件。

- 本工作副本使用 `VLM_BASE_URL=http://127.0.0.1:8000/v1` 与 `VLM_MODEL=qwen3.5-4b`，Web 进程不再加载第二份 Qwen 权重。
- Jetson 环境使用 `/home/ad/SSD/qjw/traffic_vlm/.venv-traffic`；`requirements-jetson.txt` 是设备依赖入口，遗留 `requirements.txt` 不能覆盖 NVIDIA GPU 栈。
- 运行数据、配置和日志位于 `/home/ad/SSD/qjw/traffic_vlm/runtime`，不得把验证数据库替换成业务数据库。
- 初验默认 `trained-u8`、刀具单场景、描述关闭；确认 ORT `CUDAExecutionProvider` 后再启用 fight 和描述。
- 启动 Web 使用 `runtime/bin/start-web.sh`，固定监听 `127.0.0.1:8002`；停止 Web 不会停止独立 vLLM。
- `FILES.sha256` 只校验原始交付；修改后的工作副本以 runtime/verification 下的部署清单为准。

这是开发交接，不是已通过 Orin 现场验收的生产交付。刀具误报/漏报、打架定位、设备性能及完整业务回归仍待完善；TensorRT、量化和 MiniCPM 后端未实现。模型许可需复核，模型输出不构成法律认定。
