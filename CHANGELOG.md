# Changelog

本项目的所有重要变更都将记录在此文件中。格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)，版本号遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## [1.0.0] - 2026-12-04

### Added
- **多账号 Google Colab Bridge 核心 (`src/`)**：
  - 官方 OAuth2 授权与多账号独立 Token 托管（`auth_manager.py`、`storage.py`）。
  - 完整 Colab Runtime 生命周期管理（`colab_service.py`）：CPU / T4 / L4 / G4 / A100 / H100 / TPU 创建、复用、探活、文件上传下载、代码/脚本执行与一键释放。
  - 智能账号路由与配额保护（`router.py`）：Free / Pro 分层隔离、CCU 余额查询与低余额告警、冷却期自动避让。
  - MCP Server 集成（`mcp_server.py`、`mcp_config.json`、`plugin.json`）：原生接入 Antigravity 工具生态。
- **Pro 流程可靠性与止损加固（方案 A & 方案 B）**：
  - `create_runtime` 新增 `fallback_gpus`（支持 `L4 -> T4` 等自动硬件降级回退）并返回 `hardware_fallback` 诊断信息。
  - `probe_account_eligibility` 前置 CCU 余额与实例占用探查，配合 `min_ccu_guard` 止损底线防止烧穿额度。
  - 云端视频增强引擎新增 `VIDEO_MAX_RUNTIME_SEC` 看门狗定时器，异常挂死超时自动调用 `runtime.unassign()` 止损；修复静默日志过滤与非零退出校验。
- **内置四大云端工作流技能与引擎 (`skills/` & `examples/`)**：
  - `/colab-video`（`colab_video_enhance.py` + `video_local_helper.py`）：零 `basicsr` 依赖的可组合视频降噪（SCUNet/hqdn3d）、超分（RealESRGAN via `spandrel`）与补帧（Practical-RIFE v4.25），支持短视频直出与长视频切片断点续跑。
  - `/colab-a2t`（`funasr_transcribe.py`）：FunASR 中文高精度语音转文字与说话人分离。
  - `/colab-waifu2x`（`colab_waifu2x.py` + `colab_waifu2x_studio.ipynb`）：21 模型通用图像超分、降噪、人脸修复与 SeedVR2 生成式放大。
  - `/colab-minimax-h3`：MiniMax-H3 视频生成 Free T4 / Pro 双轨工作流技能。
- **自动化验证与脱敏发布门禁**：
  - 覆盖路由、服务与视频增强链路的完整单元测试集（`tests/`），零个人凭据/路径泄漏校验通过。
