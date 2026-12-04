---
name: colab-a2t
description: >-
  High-accuracy Audio-to-Text (ASR) with speaker diarization on Google Colab GPU or CPU (FunASR:
  paraformer-zh + fsmn-vad + ct-punc + cam++). Use whenever the user invokes /colab-a2t or asks to
  transcribe audio/video files (wav/m4a/mp3/flac/mp4) on Colab, including explicit user-selected
  account CPU mode (asr-cpu-task), duration-aware Free CPU/GPU routing, one-shot cold-start
  async transcription with live ETA polling, and zip batch uploads.
---

# `colab-a2t` — Google Colab 高精度语音转文字与说话人分离（GPU / CPU 双模）

本技能封装了基于 Google Colab 的 FunASR（`paraformer-zh` + `fsmn-vad` + `ct-punc` + `cam++`）语音转写流水线，针对免费版与多账号场景固化了**热实例优先复用**、**按时长智能选型（Free CPU/GPU）**、**冷启动一步直达**、**轻量 ETA 轮询**、**批量 `.zip` 单包上传**与**单包极速回传**标准作业流程。

## 核心原则

1. **严禁使用 `colab_run_ephemeral` 进行冷启动转写**  
   单次 MCP 工具调用存在 3 分钟硬超时限制；空白容器安装依赖并下载 1GB+ 模型权重极易触发超时，留下远端幽灵实例导致 `HTTP 412 (TOO_MANY_ASSIGNMENTS)`。
2. **热实例优先 + 显式指定 CPU + 按音频时长智能路由（防限流 & 防漏费）**  
   - **① 热实例最高优先复用**：只要目标账号已存在任意健康热实例（`asr-task` 或 `asr-cpu-task`），优先直接复用省去 ~2 分钟冷启动（除非用户明确要求换 GPU/CPU）。
   - **② 显式指定账号 CPU 模式**：当用户明确要求使用某账号 CPU 或仅用 CPU（如“用 `free_acc` 的 CPU 转写”），跳过 GPU 探测，直接创建/复用 `session_name="asr-cpu-task"`（`colab_create_runtime(account=..., session_name="asr-cpu-task")`，不传 `gpu` 或 `gpu="CPU"`）。
   - **③ 免费账号冷启动按总音频时长智能分流**（先用本机 `ffprobe` 1 秒测总时长；无 `ffprobe` 时按文件体积粗估）：
     - **总时长 ≤ 15 分钟（日常电话/语音备忘）**：**优先 Free `CPU`（`asr-cpu-task`）** —— 秒分配、零 503 限流、实测 RTF ≈ `0.33`（3 分钟音频仅 ~60s），同时把免费账号稀缺的每日 T4 配额留给重 GPU 任务。
     - **总时长 > 15 分钟（长会议/大批量）**：优先尝试 **Free `T4`（`asr-task`）** -> 503/冷却且未限定免费时路由 **健康 CCU `Pro L4`（凡使用 Pro 账号均默认分配 `L4`、用完秒毁；未获确认禁止升 `A100`/`H100`）** -> 无可用 Pro 或限定免费时**自动降级 Free `CPU`（`asr-cpu-task`）**。
   - **④ CPU 自动调优 & 可选加速开关**：
     - 脚本在 `device == "cpu"` 时自动设置 `torch.set_num_threads(ncpu)`、`AutoModel(..., ncpu=ncpu)`、默认 `batch_size_s=60`（防 12.7 GB 内存 OOM）；
     - 单人录音/语音备忘（无需区分说话人）可传 **`ASR_USE_SPK="0"`** 跳过 `cam++` 声纹聚类，CPU 再提速 **25%–35%**；极速无标点可传 `ASR_USE_PUNC="0"` 省 1.13GB。
     - 二次加载若检测到本地 HF 缓存已完整，自动离线秒加载（跳过 HF HTTP 校验）。
   - **⑤ Pro 防漏费铁律**：Pro 账号（如 `pro_acc`）**严禁留热待命烧 CCU！** 必须注入 `ASR_MAX_RUNTIME_SEC="1800"`，拿到 `transcript_bundle.zip` 后**立即调用 `colab_stop_runtime` 秒毁**。
3. **远程路径铁律（Contents API 根目录规则）**  
   `colab_upload_file` / `colab_download_file` 的 `remote_path` **必须以 `content/` 开头**（无前导 `/`），服务端自动建父目录：
   - 脚本：`content/a2t_bin/funasr_transcribe.py`
   - 单文件：`content/a2t_in/<job_id>/<filename>`
   - 批量单包：`content/a2t_in/<job_id>/inputs.zip`（推荐 ≥2 文件时本地打包一次上传）
   - 单包下载：`content/a2t_out/<job_id>/transcript_bundle.zip`
4. **无损音频处理与大文件防 413 策略**  
   - **≤ 15 MB**：原样上传，零重编码、零精度损失。
   - **> 15 MB**（或 `.mp4` 视频）：有本机 `ffmpeg` 时优先抽 16kHz 单声道无损 `.flac`；若仍 > 25 MB 再转 `64kbps` 单声道 16kHz `.m4a`（人声透明压缩防 413）。

---

## 标准作业流程 (SOP)

### Step 1 — 探时长 + 选实例（热复用优先，冷启动按时长选型）

1. 用本机 `ffprobe` 1 秒探测待转写音视频的总时长 `total_sec`（同时读个人热词 `<COLAB_BRIDGE_HOME>\config\a2t_hotwords.txt` 合并上下文热词）。
2. 调用 `colab_list_runtimes(account=...)`：
   - **热路径**：若目标账号已有 `asr-task` 或 `asr-cpu-task`（且符合用户硬件要求），直接复用该 `<target_session>`，跳至 **Step 2**。
   - **冷启动**：按核心原则第 2 条选择 `asr-cpu-task`（不传 `gpu`）或 `asr-task`（Free 账号用 `gpu="T4"`，**凡使用 Pro 账号一律默认 `gpu="L4"`**）调用 `colab_create_runtime`。
     - 若遇 `TOO_MANY_ASSIGNMENTS`（HTTP 412），提示用户远端残留实例，确认后可 `stop_all_for_account=True` 清理重试。

### Step 2 — 上传脚本与音频（确保上传完成后再触发转写，杜绝并发竞态）

1. 生成唯一 `job_id`（如 `20261130-173000`）。
2. **同一轮并发上传资源（不要把 `transcribe_start` 和脚本上传放在同一轮并发）**：
   - 若为冷启动（或远端无脚本）：`colab_upload_file` 上传 `<COLAB_BRIDGE_HOME>\examples\funasr_transcribe.py` -> `content/a2t_bin/funasr_transcribe.py`。
   - **单文件**：`colab_upload_file` 上传至 `content/a2t_in/<job_id>/<filename>`。
   - **批量多文件（≥ 2 个，总包 ≤ 25 MB）**：用本地 `Compress-Archive` 或 Python `zipfile` 打成一个 `inputs.zip` 后**仅调用 1 次** `colab_upload_file` 上传至 `content/a2t_in/<job_id>/inputs.zip`（脚本 `resolve_inputs` 原生安全解压并按序批处理；若总包 > 25 MB 则分文件上传至 `content/a2t_in/<job_id>/<01_name>` 目录）。

### Step 3 — 一步直达转写（免独立 `setup_start`）、轻量 ETA 轮询与单包回传

1. **分流同步与异步**：
   - **热实例短音频同步直出**（仅限已热待命实例且 **GPU 总时长 ≤ 5 分钟 / CPU 总时长 ≤ 1.5 分钟**）：
     直接调用 `colab_exec_file` 传 `ASR_MODE="transcribe"`、`ASR_INPUT`、`ASR_OUT_DIR="/content/a2t_out/<job_id>"`、`ASR_HOTWORDS`、`ASR_SPK_NUM`（可选，单人录音可设 `ASR_USE_SPK="0"`），15–60 秒一步直出。
   - **冷启动（任意时长）或长音频 / 批量任务 → 一步直达 `transcribe_start`**（**跳过独立 `setup_start`**，worker 自动按需 `pip install` + HuggingFace 下载模型 + 原地推理，模型只加载 1 次，省 15–25s 与 2–3 轮轮询）：
     1. 调用 `colab_exec_file(..., env={"ASR_MODE": "transcribe_start", "ASR_INPUT": "/content/a2t_in/<job_id>/...", "ASR_OUT_DIR": "/content/a2t_out/<job_id>", ...})`（Pro 账号加 `"ASR_MAX_RUNTIME_SEC": "1800"`），1–2 秒返回 PID。
     2. **按 RTF / `eta_sec` 精准设定首次定时器**（避免高频盲查浪费 Token）：
        - **CPU 首次等待**：`冷启动加 110s` + `round(total_sec * 0.35)`（单人 `ASR_USE_SPK="0"` 乘 `0.25`），上限单次 360s；
        - **GPU 首次等待**：`冷启动加 80s` + `round(total_sec * 0.10)`，上限单次 180s；
     3. **轻量状态轮询（不重传 44 KB 脚本！）**：使用 `colab_exec_code` 执行极简代码直接读取状态文件与关键日志尾行：
        ```python
        import json, os, pathlib
        p = pathlib.Path("/content/a2t_out/<job_id>/transcribe_status.json")
        d = json.loads(p.read_text("utf-8")) if p.is_file() else {"state": "missing"}
        pid = int(d.get("pid") or 0)
        alive = False
        if pid:
            try: os.kill(pid, 0); alive = True
            except OSError: pass
        d["pid_alive"] = alive
        print(json.dumps(d, ensure_ascii=False))
        ```
        - 若 `state == "running"`：直接读取返回的 **`eta_sec`**（及 `completed_files`/`total_files`、`progress_pct`），按 `max(15, min(300, int(eta_sec) + 10))` 设下一次定时器；通常 **1–2 次轮询即达 `state == "done"`**。
        - 若 `state == "done"`：`d["summary"]` 已包含完整结果与输出路径。
2. **单包极速回传**：只调用 **1 次** `colab_download_file` 下载 `content/a2t_out/<job_id>/transcript_bundle.zip` 到 `<COLAB_BRIDGE_HOME>\data\outputs\a2t\<job_id>\transcript_bundle.zip`，本地 `Expand-Archive -Force` 解压即得全部 `.txt`/`.md`/`.srt`/`.json`（及 `batch_summary.json`）。

### Step 4 — 呈现结果与生命周期收尾

1. 向用户展示：设备（GPU/CPU）、音频时长、推理耗时、RTF、模型缓存命中情况、按说话人分段后的对话摘要/正文，以及本地输出文件的可点击 `file://` 链接。
2. **Free 与 Pro 差异化收尾**：
   - **Pro 账号**：下载解压确认无误后，**立即调用 `colab_stop_runtime(account=..., session_name=<target_session>)` 秒级销毁**，并注明“Pro 实例已立即销毁止费”。
   - **Free 账号**：若用户明确要求“转完即关/释放”，立即停止；否则保留当前热实例（`asr-cpu-task` 或 `asr-task`）待命，并提示后续音频可直接热复用，不用时回复“释放实例”即可关闭。
