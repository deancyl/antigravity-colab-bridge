---
name: colab-video
description: >-
  Composable GPU Video Enhancement on Google Colab (Denoise: SCUNet/hqdn3d, Super-Resolution:
  RealESRGAN/spandrel, Frame Interpolation: Practical-RIFE v4.25). Supports selecting any 1, 2, or
  all 3 tasks, local auto-scene detection with fallback to general, short-video direct and
  long-video chunked/resumable pipelines, and dynamic multi-account Free (T4) / Pro (L4/A100)
  sharding. Use whenever the user invokes /colab-video or asks to upscale, interpolate FPS, or
  denoise videos on Colab.
---

# `colab-video` — Google Colab 可组合视频增强流水线

本技能封装了基于 Google Colab GPU 的视频增强引擎（**降噪 `denoise` + 超分 `sr` + 补帧 `vfi`**），支持：
1. **任务自由组合**：支持单选（如仅超分 / 仅补帧 / 仅降噪）、双选（如降噪+超分、超分+补帧）或全选（`denoise,sr,vfi`），内部固定按最优计算序 **`denoise -> sr -> vfi`** 执行。
2. **本地优先场景识别与兜底**：调用本地 [video_local_helper.py](file:///<COLAB_BRIDGE_HOME>/examples/video_local_helper.py) 对视频做纯本地采样分析（`anime` / `real` / `lowlight_old` / `screen`），识别置信度不足时自动回退 **`general`**（全场景通用模型），也支持用户显式指定 `--scene`。
3. **短直传 + 长分片断点续传**：本地自动根据体积与时长决策 `direct`（≤40MB 且 ≤45s）或 `chunked`（按关键帧切片并分离原音轨，支持 `--resume` 断点续传与最终无损合流）。
4. **多账号动态发现与 Free/Pro 混跑分片**：绝不硬编码账号；每次先通过 `colab_list_accounts(refresh_usage=True)` 动态获取当前全部已绑定账号（包含后续新增账号），由本地 `plan-shards` 按账号类型（Pro/高 CCU 优先分配 `L4`/`A100`，Free 分配 `T4`）加权分片分发。

---

## 核心原则

1. **禁止用 `colab_run_ephemeral` 冷启动**  
   安装依赖与下载模型极易触发 MCP 180s 超时。必须复用具名会话 `session_name="video-task"`，并优先使用 **一步直达异步 `VIDEO_MODE="start"`**（由后台 `worker` 自行建目录、按需装包、离线优先加载模型并原地渲染，避免 `setup` 与 `worker` 重复加载模型）。
2. **3 行轻量状态轮询（禁止循环调用 `colab_exec_file` 查进度）**  
   后台任务启动后，使用 3 行 `colab_exec_code` 读取 `status.json`（仅 ~2s、极省 Token 且维持免费版 T4 内核心跳不掉线）；仅在需要排查 `worker.log` 报错尾部时才调用 `VIDEO_MODE="status"`。
3. **同进程多切片批处理 & 8~10 秒防回收切片**  
   - 免费版 T4 无心跳 ~12 分钟易被回收：长视频在免费 T4 上建议使用 **`--chunk-sec 8`**（单片 1080p→4K 仅 ~4~5 分钟）并每 **2.5~3 分钟** 轻量轮询一次。
   - 同一账号分配多个切片时，推荐把该账号分片打成单个 `.zip`（或传入目录/逗号分隔路径）交给一次 `VIDEO_MODE="start"` 在**同一个 `worker` 进程内顺序跑完**，第 2 片起 100% 命中显存常驻缓存，每完成一片立即写入 `completed_outputs` 供边跑边下。
4. **GPU/CPU 边界与免费 T4 `HTTP 503` 限流处置**  
   - **仅当任务为纯 `denoise` 且走 `ffmpeg_hqdn3d` 时**可降级至免费 CPU；凡涉及 AI 超分（`sr`）、补帧（`vfi`）或 `SCUNet` 降噪均必须使用 GPU。
   - 当免费账号 `T4` 返回 **`HTTP 503 Service Unavailable`**（动态限流冷却 10 分钟）时，检查 `colab_list_accounts(refresh_usage=True)` 是否存在健康 Pro 账号（如 `pro_acc`），及时提示或切换至 Pro `L4`（配 `VIDEO_MAX_RUNTIME_SEC="2700"` 看门狗 + 用完即毁）。
5. **远程路径铁律（Contents API 根目录规则）**  
   传递给 `colab_upload_file` / `colab_download_file` 的 `remote_path` **必须以 `content/` 开头（无前导 `/`）**：
   - 脚本部署：`content/video_bin/colab_video_enhance.py`（对应 `/content/video_bin/colab_video_enhance.py`）
   - 输入切片/压缩包：`content/video_in/<job_id>/chunk_0000.mp4` 或 `content/video_in/<job_id>/chunks.zip`
   - 输出切片：`content/video_out/<job_id>/chunk_0000.mp4`
6. **本地 Python 解释器约定**  
   始终使用 `<COLAB_BRIDGE_HOME>\.venv\Scripts\python.exe` 运行 [video_local_helper.py](file:///<COLAB_BRIDGE_HOME>/examples/video_local_helper.py)（零额外 pip 依赖，自动多级探测本机 `ffmpeg` / `ffprobe`）。

---

## 标准作业流程 (SOP)

### Step 0 — 本地探测、场景识别与任务确认

1. 生成唯一 `job_id`（例如 `20261129-220000`），工作目录为：
   `<COLAB_BRIDGE_HOME>\data\outputs\video\<job_id>\`
2. 解析用户请求的增强子集 `TASKS`（支持 `denoise`、`sr`、`vfi` 的任意 1 个、2 个或 `denoise,sr,vfi`），并在本地执行探测与切片准备：
   ```powershell
   & "<COLAB_BRIDGE_HOME>\.venv\Scripts\python.exe" `
     "<COLAB_BRIDGE_HOME>\examples\video_local_helper.py" `
     split "<本地视频路径>" `
     --job-dir "<COLAB_BRIDGE_HOME>\data\outputs\video\<job_id>" `
     --tasks "<denoise,sr,vfi子集>" `
     --scene "auto" `
     --scale 2 `
     --quality "balanced" `
     --vfi-mult 2
   ```
   - 若为断点续传任务，追加 `--resume`。
   - 若用户明确指定场景（如“动漫”、“老片”、“录屏”），传入 `--scene anime|lowlight_old|screen|real|general`。
3. 读取输出中的 `manifest`：向用户展示本地识别的 `detected_scene`（若触发兜底会显示 `fallback_to_general=true` -> `general`）、`models` 推荐方案、以及 `transfer_mode`（`direct` 或 `chunked` 切片数）。

### Step 1 — 动态发现可用账号与算力分片

1. **动态获取账号**：调用 `colab_list_accounts(refresh_usage=True)` 并同时调用 `colab_list_runtimes()` 检查现存运行中实例。
2. 将 `colab_list_accounts` 的 JSON 结果保存至 `<job_dir>\accounts.json`（临时输入），调用本地分片规划器：
   ```powershell
   & "<COLAB_BRIDGE_HOME>\.venv\Scripts\python.exe" `
     "<COLAB_BRIDGE_HOME>\examples\video_local_helper.py" `
     plan-shards `
     --manifest "<job_dir>\manifest.json" `
     --accounts-json "<job_dir>\accounts.json"
   ```
3. **三级火箭与 A100 门禁决策调度**：
   - **三级火箭冒烟试跑（推荐对全开/未知重片）**：若开启多个模型或首次处理长片，先挑第 1 个短切片发给 Free `T4`（0 CCU）或以单切片验证链路，确认零依赖错误与格式合规后，再把剩余切片派发给 Pro `L4` 全速并发。
   - **默认锁 `L4`，`A100` 需明确审批**：`plan-shards` 默认给健康 Pro 账号配发 **`L4`**（24GB 显存且性价比最高）；仅当显存刚需（> 24GB）且用户明确批准预算时才加 `--prefer-a100`。若 `plan-shards` 返回低 CCU `warnings`（`< 15 CCU`），先告警用户并停止派发高耗卡。
   - `direct` 模式（单文件）或仅 1 个可用账号：使用第 1 个选中的账号及建议 GPU；`chunked` 模式且存在 ≥2 个可用账号：按 `assignments` 并行分发。

### Step 2 — 一步直达冷启动或热复用 (`session_name="video-task"`)

对每个参与本次任务的 `(account, gpu)`：
1. 若 `colab_list_runtimes` 中该账号已有 `session_name="video-task"`（或匹配的存活 GPU runtime），跳过创建直接复用。
2. 否则执行轻量化准备（无需单独跑 `VIDEO_MODE="setup"`，避免模型加载两次）：
   - **创建运行时**：
     - Pro 账号推荐附带快速降级链：`colab_create_runtime(account=..., gpu="L4", fallback_gpus=["T4"], session_name="video-task")`（L4 池无货时 30s 内无缝降级至同账号 Pro T4，杜绝 3 分钟 MCP 超时）。
     - Free 账号使用：`colab_create_runtime(account=..., gpu="T4", session_name="video-task")`。
     - 若遇 `HTTP 412 (TOO_MANY_ASSIGNMENTS)`，提示或按策略释放残留后重试；若免费 T4 遇 `HTTP 503` 限流冷却，按原则 4 改派其他空闲账号或切换 Pro `L4`。
   - **上传脚本与输入**（`colab_upload_file` 已支持自动建父目录；多切片推荐打包单个 `chunks.zip` 一次上传）：
     1. `colab_upload_file(account=..., session_name="video-task", local_path="<COLAB_BRIDGE_HOME>\\examples\\colab_video_enhance.py", remote_path="content/video_bin/colab_video_enhance.py")`
     2. `colab_upload_file(account=..., session_name="video-task", local_path="<单切片或 chunks.zip>", remote_path="content/video_in/<job_id>/<文件名>")`
   - *(仅当需要极短片走同步 `VIDEO_MODE="run"` 热复用时，才按需先运行一次 `VIDEO_MODE="setup"` 预热主内核缓存。)*

### Step 3 — 云端渲染、3 行轻量轮询与状态回写

1. **启动后台渲染（支持单文件、目录、逗号列表或 `.zip` 同进程批跑）**：
   - 调用 `colab_exec_file(..., local_path="...\\colab_video_enhance.py", env={...})` 设 `VIDEO_MODE="start"`（内置 5 秒脚本落盘等待，防并发上传竞态；`worker` 自动按需装包、离线优先加载模型并依次渲染所有切片）：
     - `direct` 模式：`VIDEO_KEEP_AUDIO="1"`；`chunked` 模式：`VIDEO_KEEP_AUDIO="0"`（由本地 `merge` 统一无损回封原音轨）。
     - Pro 账号强制注入 `VIDEO_MAX_RUNTIME_SEC="2700"`（45 分钟熔断自毁保护）。
2. **3 行轻量状态轮询（每 2.5~3 分钟或按 `eta_sec` 定时巡检）**：
   ```python
   import json, pathlib
   d = json.loads(pathlib.Path("/content/video_out/<job_id>/status.json").read_text())
   print(f"STATE:{d.get('state')} STAGE:{d.get('stage')} ITEM:{d.get('completed_items',0)}/{d.get('total_items',1)} PCT:{d.get('progress_pct')} FPS:{d.get('proc_fps')} ETA:{d.get('eta_sec')}s OUTS:{len(d.get('completed_outputs',[]))}")
   ```
   - 批跑模式下，每当 `completed_outputs` 新增已完成切片，可立即 `colab_download_file` 边跑边回传到本地并原子记账，彻底免疫长任务中途回收丢进度。
3. **回传产物并原子记账**：
   - `colab_download_file(..., remote_path=chunk["remote_out"], local_path=chunk["local_out"])`
   - 调用 `video_local_helper.py update-chunk --manifest <job_dir>\manifest.json --chunk-id <chunk_id> --status done --account <acc> --gpu <gpu> --local-out <local_out> [--meta-json '{"models":...,"encoder_used":...}']`（传入云端实际执行的 `models` 与 `encoder_used`，确保最终 `report.md` / `report.json` 与实际执行完全一致）。
   - 若某分片因配额/断连失败，标记 `--status failed --error "..."` 后，重新运行 `plan-shards` 将剩余未完成分片改派给其他健康账号继续，已完成分片 100% 保留。

### Step 4 — 本地拼接合流、核验与实例生命周期管理

1. 全部切片 `done` 后执行本地合流：
   ```powershell
   & "<COLAB_BRIDGE_HOME>\.venv\Scripts\python.exe" `
     "<COLAB_BRIDGE_HOME>\examples\video_local_helper.py" `
     merge --manifest "<job_dir>\manifest.json"
   ```
2. 检查生成的 `report.md`、`report.json` 与最终 `.mp4`（含 `ffprobe` 校验分辨率、帧率、音轨与时长），向用户展示前/后对比指标及可点击 `file://` 链接。
3. **分档实例生命周期管理（Pro 秒级强销毁）**：
   - **所有 Pro 账号（`teardown_policy["immediate_stop_accounts"]`）**：在分片下载并本地校验通过后，**立即逐一调用 `colab_stop_runtime(account=..., session_name="video-task")` 秒级销毁**（严禁让 Pro `video-task` 留在云端挂机待命）。
   - **Free 账号（`teardown_policy["optional_keep_accounts"]`）**：默认提示用户 Free 实例可短暂保留以加速下一段，或按用户要求关闭；绝不强制关停正在跑其他任务的 Free 运行时。
