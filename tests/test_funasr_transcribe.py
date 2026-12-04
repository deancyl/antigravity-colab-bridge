"""Offline unit tests for examples/funasr_transcribe.py (setup/transcribe warm cache, zip, batch & cleanup)."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
SCRIPT_PATH = EXAMPLES_DIR / "funasr_transcribe.py"


def _load_transcribe_module():
    spec = importlib.util.spec_from_file_location("funasr_transcribe_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_summary_json(stdout_text: str, marker: str = "=== FUNASR_SUMMARY ===") -> dict:
    _, _, tail = stdout_text.partition(marker)
    return json.loads(tail.strip())


class FunASRTranscribeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="colab_a2t_test_"))
        self.out_dir = self.tmp_dir / "out"
        self.work_dir = self.tmp_dir / "work"
        self.managed_in_dir = self.tmp_dir / "a2t_in"
        self.external_dir = self.tmp_dir / "external"
        self.managed_in_dir.mkdir(parents=True, exist_ok=True)
        self.external_dir.mkdir(parents=True, exist_ok=True)

        self.audio_file = self.external_dir / "sample.wav"
        self.audio_file.write_bytes(b"RIFF0000WAVEfmt ")

        self.init_calls = []
        self.generate_calls = []
        self.empty_cache_calls = 0

        test_case = self

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_name(_idx: int = 0) -> str:
                return "Tesla T4"

            @staticmethod
            def reset_peak_memory_stats() -> None:
                return None

            @staticmethod
            def max_memory_allocated() -> int:
                return 512 * 1024 * 1024

            @staticmethod
            def empty_cache() -> None:
                test_case.empty_cache_calls += 1

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]

        class FakeAutoModel:
            def __init__(self, **kwargs) -> None:
                test_case.init_calls.append(kwargs)

            def generate(self, **kwargs):
                test_case.generate_calls.append(kwargs)
                return [
                    {
                        "text": "你好，请问需要什么帮助？",
                        "sentence_info": [
                            {"spk": 0, "start": 0, "end": 1200, "text": "你好，"},
                            {"spk": 1, "start": 1300, "end": 2800, "text": "请问需要什么帮助？"},
                        ],
                    }
                ]

        fake_funasr = types.ModuleType("funasr")
        fake_funasr.AutoModel = FakeAutoModel  # type: ignore[attr-defined]

        fake_modelscope = types.ModuleType("modelscope")
        fake_hf = types.ModuleType("huggingface_hub")

        fake_soundfile = types.ModuleType("soundfile")

        class FakeInfo:
            duration = 2.8

        fake_soundfile.info = lambda _path: FakeInfo()  # type: ignore[attr-defined]

        self.fake_modules = {
            "torch": fake_torch,
            "funasr": fake_funasr,
            "modelscope": fake_modelscope,
            "huggingface_hub": fake_hf,
            "soundfile": fake_soundfile,
        }
        self._clear_main_cache()

    def tearDown(self) -> None:
        self._clear_main_cache()
        for attempt in range(3):
            try:
                if self.tmp_dir.exists():
                    shutil.rmtree(self.tmp_dir)
                break
            except PermissionError:
                if attempt == 2:
                    raise
                time.sleep(0.1)

    @staticmethod
    def _clear_main_cache() -> None:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and hasattr(main_mod, "_COLAB_A2T_MODEL_CACHE"):
            delattr(main_mod, "_COLAB_A2T_MODEL_CACHE")

    def test_load_hotwords_ignores_comments_and_deduplicates(self) -> None:
        mod = _load_transcribe_module()
        hw_file = self.tmp_dir / "hotwords.txt"
        hw_file.write_text("# comment\n\n招商银行 招乎\n95555 招乎\n", encoding="utf-8")
        with patch.dict(
            os.environ,
            {
                "ASR_HOTWORDS": "# inline comment\n招商银行 缴费券",
                "ASR_HOTWORDS_FILE": str(hw_file),
            },
            clear=False,
        ):
            merged = mod.load_hotwords()
        self.assertEqual(merged, "招商银行 缴费券 招乎 95555")

    def test_setup_then_transcribe_reuses_cache_clears_env_and_bundles_zip(self) -> None:
        mod = _load_transcribe_module()

        with patch.dict(sys.modules, self.fake_modules):
            # 1. setup mode: warms cache and clears ASR_* env on exit
            setup_buf = io.StringIO()
            os.environ["ASR_MODE"] = "setup"
            os.environ["ASR_MANAGED_IN_DIR"] = str(self.managed_in_dir)
            with contextlib.redirect_stdout(setup_buf):
                mod.main()

            setup_out = setup_buf.getvalue()
            self.assertIn("=== FUNASR_SETUP_READY ===", setup_out)
            self.assertEqual(len(self.init_calls), 1)
            self.assertEqual(len(self.generate_calls), 0)
            self.assertNotIn("ASR_MODE", os.environ)
            self.assertNotIn("ASR_MANAGED_IN_DIR", os.environ)

            # 2. transcribe mode: reuses warm cache, packs zip, returns markdown, cleans work only
            def fake_prepare_audio(_spec: str, work_dir: Path):
                work_dir.mkdir(parents=True, exist_ok=True)
                norm = work_dir / "normalized_16k.wav"
                norm.write_bytes(b"FAKEWAV")
                return norm, 2.8

            transcribe_buf = io.StringIO()
            os.environ.update(
                {
                    "ASR_MODE": "transcribe",
                    "ASR_INPUT": str(self.audio_file),
                    "ASR_OUT_DIR": str(self.out_dir),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                    "ASR_HOTWORDS": "招商银行 缴费券",
                    "ASR_SPK_NUM": "2",
                    "ASR_CLEANUP_WORK": "1",
                    "ASR_CLEANUP_INPUT": "1",
                    "ASR_BUNDLE_ZIP": "1",
                }
            )
            with patch.object(mod, "prepare_audio", side_effect=fake_prepare_audio), contextlib.redirect_stdout(
                transcribe_buf
            ):
                mod.main()

            # All ASR_* env vars must be purged after execution
            for key in ("ASR_MODE", "ASR_INPUT", "ASR_SPK_NUM", "ASR_HOTWORDS"):
                self.assertNotIn(key, os.environ)

            self.assertEqual(len(self.init_calls), 1)
            self.assertEqual(len(self.generate_calls), 1)
            self.assertEqual(self.generate_calls[0].get("hotword"), "招商银行 缴费券")
            self.assertEqual(self.generate_calls[0].get("preset_spk_num"), 2)

            summary = _parse_summary_json(transcribe_buf.getvalue())
            self.assertIn("markdown", summary)
            self.assertIn("说话人 0", summary["markdown"])

            zip_path = self.out_dir / "transcript_bundle.zip"
            self.assertTrue(zip_path.exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                self.assertEqual(
                    sorted(zf.namelist()),
                    ["transcript.json", "transcript.md", "transcript.srt", "transcript.txt"],
                )

            # Temporary WAV deleted; external audio outside managed_in_dir must NOT be deleted
            self.assertFalse((self.work_dir / "normalized_16k.wav").exists())
            self.assertTrue(self.audio_file.exists())

    def test_batch_directory_mode_and_managed_input_cleanup(self) -> None:
        mod = _load_transcribe_module()
        job_in = self.managed_in_dir / "job1"
        job_in.mkdir(parents=True, exist_ok=True)
        clip1 = job_in / "01_first.wav"
        clip2 = job_in / "02_second.m4a"
        clip1.write_bytes(b"FAKE1")
        clip2.write_bytes(b"FAKE2")

        def fake_prepare_audio(spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"NORM")
            return norm, 2.8

        batch_out = self.out_dir / "batch"
        batch_buf = io.StringIO()
        with patch.dict(sys.modules, self.fake_modules), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ):
            os.environ.update(
                {
                    "ASR_MODE": "full",
                    "ASR_INPUT": str(job_in),
                    "ASR_OUT_DIR": str(batch_out),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                    "ASR_CLEANUP_INPUT": "1",
                    "ASR_BUNDLE_ZIP": "1",
                }
            )
            with contextlib.redirect_stdout(batch_buf):
                mod.main()

        self.assertEqual(len(self.init_calls), 1)
        self.assertEqual(len(self.generate_calls), 2)
        self.assertGreaterEqual(self.empty_cache_calls, 2)

        summary = _parse_summary_json(batch_buf.getvalue())
        self.assertTrue(summary["batch"])
        self.assertEqual(summary["count"], 2)
        self.assertTrue((batch_out / "batch_summary.json").exists())

        zip_path = batch_out / "transcript_bundle.zip"
        self.assertTrue(zip_path.exists())
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("batch_summary.json", names)
            self.assertIn("01_01_first/transcript.md", names)
            self.assertIn("02_02_second/transcript.srt", names)

        # Managed input files and empty job subdir were cleaned up safely
        self.assertFalse(clip1.exists())
        self.assertFalse(clip2.exists())
        self.assertFalse(job_in.exists())

    def test_invalid_asr_mode_raises_and_clears_env(self) -> None:
        mod = _load_transcribe_module()
        os.environ["ASR_MODE"] = "invalid"
        with patch.dict(sys.modules, self.fake_modules):
            with self.assertRaises(ValueError):
                mod.main()
        self.assertNotIn("ASR_MODE", os.environ)

    def test_watchdog_timer_arms_and_cancels_cleanly(self) -> None:
        mod = _load_transcribe_module()
        with patch.dict(sys.modules, self.fake_modules):
            os.environ["ASR_MODE"] = "setup"
            os.environ["ASR_MAX_RUNTIME_SEC"] = "60"
            os.environ["ASR_MANAGED_IN_DIR"] = str(self.managed_in_dir)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.main()
            self.assertIn("=== FUNASR_SETUP_READY ===", buf.getvalue())
        self.assertNotIn("ASR_MAX_RUNTIME_SEC", os.environ)

    def test_async_setup_start_worker_and_status(self) -> None:
        mod = _load_transcribe_module()
        setup_dir = self.tmp_dir / "a2t_setup"
        fake_proc = types.SimpleNamespace(pid=os.getpid())

        with patch.object(mod.subprocess, "Popen", return_value=fake_proc) as popen_mock:
            os.environ.update(
                {
                    "ASR_MODE": "setup_start",
                    "ASR_SETUP_DIR": str(setup_dir),
                    "ASR_SCRIPT_PATH": str(SCRIPT_PATH),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                }
            )
            start_buf = io.StringIO()
            with contextlib.redirect_stdout(start_buf):
                mod.main()

            self.assertEqual(popen_mock.call_count, 1)
            started_payload = _parse_summary_json(start_buf.getvalue(), "=== FUNASR_SETUP_STARTED ===")
            self.assertTrue(started_payload["ok"])
            self.assertEqual(started_payload["pid"], os.getpid())
            popen_env = popen_mock.call_args.kwargs["env"]
            self.assertEqual(popen_env["ASR_MODE"], "setup_worker")

        # Simulate setup_worker completion offline
        with patch.dict(sys.modules, self.fake_modules):
            os.environ.update(
                {
                    "ASR_MODE": "setup_worker",
                    "ASR_SETUP_DIR": str(setup_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                }
            )
            worker_buf = io.StringIO()
            with contextlib.redirect_stdout(worker_buf):
                mod.main()
            self.assertIn("=== FUNASR_SETUP_READY ===", worker_buf.getvalue())

        # Query setup_status and verify ready state
        os.environ.update({"ASR_MODE": "setup_status", "ASR_SETUP_DIR": str(setup_dir)})
        status_buf = io.StringIO()
        with contextlib.redirect_stdout(status_buf):
            mod.main()
        status_payload = _parse_summary_json(status_buf.getvalue(), "=== FUNASR_SETUP_STATUS ===")
        self.assertEqual(status_payload["state"], "ready")
        self.assertTrue(status_payload["ok"])
        self.assertEqual(status_payload["progress_pct"], 100.0)
        self.assertNotIn("ASR_MODE", os.environ)
        self.assertNotIn("ASR_SETUP_DIR", os.environ)

    def test_hf_default_hub_fallback_to_ms_and_optional_punc(self) -> None:
        mod = _load_transcribe_module()
        calls: list[dict] = []

        class FallbackAutoModel:
            def __init__(self, **kwargs) -> None:
                calls.append(kwargs)
                if kwargs.get("hub") == "hf":
                    raise RuntimeError("HF simulated 503")

            def generate(self, **kwargs):
                return [{"text": "测试", "sentence_info": [{"spk": 0, "start": 0, "end": 500, "text": "测试"}]}]

        fake_funasr_fb = types.ModuleType("funasr")
        fake_funasr_fb.AutoModel = FallbackAutoModel  # type: ignore[attr-defined]
        mods = dict(self.fake_modules)
        mods["funasr"] = fake_funasr_fb

        with patch.dict(sys.modules, mods):
            _, _, hit, used_hub = mod.get_or_load_model("cuda:0", hub="hf", use_punc=False)
            self.assertFalse(hit)
            self.assertEqual(used_hub, "ms")
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["model"], "funasr/paraformer-zh")
            self.assertEqual(calls[0]["hub"], "hf")
            self.assertNotIn("punc_model", calls[0])
            self.assertEqual(calls[1]["model"], "paraformer-zh")
            self.assertEqual(calls[1]["hub"], "ms")
            self.assertNotIn("punc_model", calls[1])

    def test_tail_lines_strips_ansi_and_blank_lines(self) -> None:
        mod = _load_transcribe_module()
        log_file = self.tmp_dir / "noisy.log"
        log_file.write_text(
            "line1\n\n\rprogress 10%\rmodel.pt: 25%\x1b[A\x1b[A\n   \nline2\n",
            encoding="utf-8",
        )
        cleaned = mod._tail_lines(log_file, max_lines=10)
        self.assertEqual(cleaned, ["line1", "model.pt: 25%", "line2"])

    def test_async_transcribe_start_worker_and_status(self) -> None:
        mod = _load_transcribe_module()
        async_out = self.tmp_dir / "async_out"
        fake_proc = types.SimpleNamespace(pid=os.getpid())

        with patch.object(mod.subprocess, "Popen", return_value=fake_proc) as popen_mock:
            os.environ.update(
                {
                    "ASR_MODE": "transcribe_start",
                    "ASR_INPUT": str(self.audio_file),
                    "ASR_OUT_DIR": str(async_out),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                    "ASR_SCRIPT_PATH": str(SCRIPT_PATH),
                }
            )
            start_buf = io.StringIO()
            with contextlib.redirect_stdout(start_buf):
                mod.main()
            self.assertEqual(popen_mock.call_count, 1)
            started = _parse_summary_json(start_buf.getvalue(), "=== FUNASR_TRANSCRIBE_STARTED ===")
            self.assertTrue(started["ok"])
            cfg_file = popen_mock.call_args.kwargs["env"]["ASR_JOB_CONFIG"]
            self.assertTrue(Path(cfg_file).is_file())

        def fake_prepare_audio(_spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"FAKEWAV")
            return norm, 2.8

        with patch.dict(sys.modules, self.fake_modules), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ):
            os.environ.update({"ASR_MODE": "transcribe_worker", "ASR_JOB_CONFIG": cfg_file})
            worker_buf = io.StringIO()
            with contextlib.redirect_stdout(worker_buf):
                mod.main()
            self.assertTrue(self.generate_calls[-1].get("disable_pbar"))

        os.environ.update({"ASR_MODE": "transcribe_status", "ASR_OUT_DIR": str(async_out)})
        status_buf = io.StringIO()
        with contextlib.redirect_stdout(status_buf):
            mod.main()
        status = _parse_summary_json(status_buf.getvalue(), "=== FUNASR_TRANSCRIBE_STATUS ===")
        self.assertEqual(status["state"], "done")
        self.assertTrue(status["ok"])
        self.assertTrue((async_out / "transcript_bundle.zip").exists())
        self.assertEqual(status["summary"]["meta"]["hub"], "hf")

    def test_cpu_mode_auto_tunes_batch_size_and_ncpu(self) -> None:
        mod = _load_transcribe_module()
        cpu_out = self.tmp_dir / "cpu_out"
        set_threads_calls: list[int] = []

        fake_torch_cpu = types.ModuleType("torch")
        fake_torch_cpu.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
            is_available=lambda: False,
        )
        fake_torch_cpu.set_num_threads = lambda n: set_threads_calls.append(int(n))  # type: ignore[attr-defined]

        cpu_mods = dict(self.fake_modules)
        cpu_mods["torch"] = fake_torch_cpu

        def fake_prepare_audio(_spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"FAKEWAV")
            return norm, 3.0

        with patch.dict(sys.modules, cpu_mods), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ):
            os.environ.update(
                {
                    "ASR_MODE": "transcribe",
                    "ASR_INPUT": str(self.audio_file),
                    "ASR_OUT_DIR": str(cpu_out),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                    "ASR_NCPU": "4",
                }
            )
            os.environ.pop("ASR_BATCH_SIZE_S", None)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.main()

        self.assertEqual(set_threads_calls, [4])
        self.assertEqual(self.init_calls[-1]["device"], "cpu")
        self.assertEqual(self.init_calls[-1]["ncpu"], 4)
        self.assertEqual(self.generate_calls[-1]["batch_size_s"], 60)

        summary = _parse_summary_json(buf.getvalue())
        self.assertEqual(summary["meta"]["device"], "cpu")
        self.assertEqual(summary["meta"]["batch_size_s"], 60)
        self.assertEqual(summary["meta"]["ncpu"], 4)
        self.assertNotIn("ASR_NCPU", os.environ)

    def test_tail_lines_filters_hf_http_and_syntax_warning_noise(self) -> None:
        mod = _load_transcribe_module()
        log_file = self.tmp_dir / "hf_noisy.log"
        log_file.write_text(
            "\n".join(
                [
                    "[setup] Installing missing packages",
                    "/usr/local/lib/python3.13/dist-packages/pydub/utils.py:300: SyntaxWarning: invalid escape sequence",
                    '2026-11-30 08:56:54,299 [INFO] HTTP Request: HEAD https://huggingface.co/funasr/ct-punc/resolve/main/README.md "HTTP/1.1 307"',
                    '2026-11-30 08:56:54,345 [INFO] HTTP Request: GET https://huggingface.co/api/resolve-cache/models/funasr/ct-punc "HTTP/1.1 200 OK"',
                    "[asr] Device=cpu (CPU), audio=/content/asr_work/normalized_16k.wav (194.09s)",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        cleaned = mod._tail_lines(log_file, max_lines=10)
        self.assertEqual(
            cleaned,
            [
                "[setup] Installing missing packages",
                "[asr] Device=cpu (CPU), audio=/content/asr_work/normalized_16k.wav (194.09s)",
            ],
        )

        # Fallback when all lines are noisy: never returns empty list
        only_noise = self.tmp_dir / "only_noise.log"
        only_noise.write_text(
            'HTTP Request: HEAD https://huggingface.co/funasr/campplus/resolve/main/a.json\n',
            encoding="utf-8",
        )
        self.assertEqual(len(mod._tail_lines(only_noise, max_lines=5)), 1)

    def test_zip_batch_input_extracts_cleans_and_blocks_zip_slip(self) -> None:
        mod = _load_transcribe_module()
        job_in = self.managed_in_dir / "zip_job"
        job_in.mkdir(parents=True, exist_ok=True)
        good_zip = job_in / "inputs.zip"
        with zipfile.ZipFile(good_zip, "w") as zf:
            zf.writestr("02_second.m4a", b"M4A2")
            zf.writestr("01_first.m4a", b"M4A1")
            zf.writestr("__MACOSX/._01_first.m4a", b"JUNK")
            zf.writestr("notes.txt", b"IGNORED")

        zip_out = self.tmp_dir / "zip_out"

        def fake_prepare_audio(spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"FAKEWAV")
            return norm, 10.0

        with patch.dict(sys.modules, self.fake_modules), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ), patch.object(mod, "_probe_duration_sec", return_value=10.0):
            os.environ.update(
                {
                    "ASR_MODE": "transcribe",
                    "ASR_INPUT": str(good_zip),
                    "ASR_OUT_DIR": str(zip_out),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                }
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.main()

        summary = _parse_summary_json(buf.getvalue())
        self.assertTrue(summary["batch"])
        self.assertEqual(summary["count"], 2)
        self.assertIn("01_first.m4a", summary["items"][0]["input"])
        self.assertIn("02_second.m4a", summary["items"][1]["input"])
        # Original managed zip and temporary extract dir cleaned up cleanly
        self.assertFalse(good_zip.exists())
        self.assertFalse((self.work_dir / "zip_inputs").exists())

        # Adversarial Zip-Slip must be blocked
        evil_zip = self.tmp_dir / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escape.wav", b"EVIL")
        with self.assertRaises(ValueError):
            mod.resolve_inputs(str(evil_zip), extract_root=self.work_dir / "evil_extract")

    def test_use_spk_disabled_skips_cam_plus_and_preset_spk(self) -> None:
        mod = _load_transcribe_module()
        no_spk_out = self.tmp_dir / "no_spk_out"

        def fake_prepare_audio(_spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"FAKEWAV")
            return norm, 4.0

        with patch.dict(sys.modules, self.fake_modules), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ):
            os.environ.update(
                {
                    "ASR_MODE": "transcribe",
                    "ASR_INPUT": str(self.audio_file),
                    "ASR_OUT_DIR": str(no_spk_out),
                    "ASR_WORK_DIR": str(self.work_dir),
                    "ASR_MANAGED_IN_DIR": str(self.managed_in_dir),
                    "ASR_USE_SPK": "0",
                    "ASR_SPK_NUM": "2",
                }
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.main()

        self.assertNotIn("spk_model", self.init_calls[-1])
        self.assertNotIn("preset_spk_num", self.generate_calls[-1])
        summary = _parse_summary_json(buf.getvalue())
        self.assertFalse(summary["meta"]["use_spk"])
        self.assertNotIn("ASR_USE_SPK", os.environ)

    def test_local_hf_cache_loads_offline_and_falls_back_online(self) -> None:
        mod = _load_transcribe_module()
        fake_hub_cache = self.tmp_dir / "hf_hub_cache"
        for repo in ("funasr/paraformer-zh", "funasr/fsmn-vad", "funasr/ct-punc", "funasr/campplus"):
            snap = fake_hub_cache / f"models--{repo.replace('/', '--')}" / "snapshots" / "rev1"
            snap.mkdir(parents=True, exist_ok=True)
            (snap / "config.yaml").write_text("ok: true\n", encoding="utf-8")

        offline_flags_seen: list[str | None] = []

        class OfflineFallbackAutoModel:
            def __init__(self, **kwargs) -> None:
                flag = os.environ.get("HF_HUB_OFFLINE")
                offline_flags_seen.append(flag)
                if flag == "1":
                    raise RuntimeError("Simulated incomplete offline snapshot")

        fake_funasr_mod = types.ModuleType("funasr")
        fake_funasr_mod.AutoModel = OfflineFallbackAutoModel  # type: ignore[attr-defined]
        mods = dict(self.fake_modules)
        mods["funasr"] = fake_funasr_mod

        prev_cache = os.environ.get("HF_HUB_CACHE")
        try:
            os.environ["HF_HUB_CACHE"] = str(fake_hub_cache)
            os.environ.pop("HF_HUB_OFFLINE", None)
            with patch.dict(sys.modules, mods):
                _, _, hit, used_hub = mod.get_or_load_model("cpu", hub="hf", use_punc=True, use_spk=True)
            self.assertFalse(hit)
            self.assertEqual(used_hub, "hf")
            self.assertEqual(offline_flags_seen, ["1", None])
            self.assertNotIn("HF_HUB_OFFLINE", os.environ)
        finally:
            if prev_cache is None:
                os.environ.pop("HF_HUB_CACHE", None)
            else:
                os.environ["HF_HUB_CACHE"] = prev_cache

    def test_batch_progress_callback_and_eta_sec_in_worker(self) -> None:
        mod = _load_transcribe_module()
        job_in = self.managed_in_dir / "prog_batch"
        job_in.mkdir(parents=True, exist_ok=True)
        (job_in / "01_a.m4a").write_bytes(b"A")
        (job_in / "02_b.m4a").write_bytes(b"B")
        prog_out = self.tmp_dir / "prog_out"
        prog_out.mkdir(parents=True, exist_ok=True)

        cfg_path = prog_out / "transcribe_job.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "mode": "transcribe_worker",
                    "hub": "hf",
                    "use_punc": True,
                    "use_spk": True,
                    "input_spec": str(job_in),
                    "out_dir": str(prog_out),
                    "work_dir": str(self.work_dir),
                    "managed_in_dir": str(self.managed_in_dir),
                    "hotwords": "",
                    "batch_size_s": None,
                    "ncpu": None,
                    "preset_spk_num": None,
                    "cleanup_work": True,
                    "cleanup_input": True,
                    "bundle_zip": True,
                }
            ),
            encoding="utf-8",
        )

        observed_writes: list[dict] = []
        orig_atomic = mod._atomic_write_json

        def spy_atomic(path: Path, payload):
            if path.name == "transcribe_status.json":
                observed_writes.append(dict(payload))
            orig_atomic(path, payload)

        def fake_prepare_audio(_spec: str, work_dir: Path):
            work_dir.mkdir(parents=True, exist_ok=True)
            norm = work_dir / "normalized_16k.wav"
            norm.write_bytes(b"FAKEWAV")
            return norm, 100.0

        with patch.dict(sys.modules, self.fake_modules), patch.object(
            mod, "prepare_audio", side_effect=fake_prepare_audio
        ), patch.object(mod, "_probe_duration_sec", return_value=100.0), patch.object(
            mod, "_atomic_write_json", side_effect=spy_atomic
        ):
            os.environ.update({"ASR_MODE": "transcribe_worker", "ASR_JOB_CONFIG": str(cfg_path)})
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.main()

        transcribing_events = [w for w in observed_writes if w.get("stage") == "transcribing"]
        self.assertGreaterEqual(len(transcribing_events), 2)
        self.assertEqual(transcribing_events[0]["total_files"], 2)
        self.assertEqual(transcribing_events[0]["total_audio_sec"], 200.0)
        self.assertIn("eta_sec", transcribing_events[0])
        self.assertGreater(transcribing_events[0]["eta_sec"], 0.0)
        self.assertEqual(observed_writes[-1]["state"], "done")
        self.assertEqual(observed_writes[-1]["eta_sec"], 0.0)
        self.assertEqual(observed_writes[-1]["progress_pct"], 100.0)

    def test_resolve_script_path_waits_for_concurrent_upload(self) -> None:
        mod = _load_transcribe_module()
        delayed_path = self.tmp_dir / "delayed_bin" / "funasr_transcribe.py"

        def _writer() -> None:
            time.sleep(0.3)
            delayed_path.parent.mkdir(parents=True, exist_ok=True)
            delayed_path.write_text("# uploaded\n", encoding="utf-8")

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        prev_script = os.environ.get("ASR_SCRIPT_PATH")
        try:
            os.environ["ASR_SCRIPT_PATH"] = str(delayed_path)
            # Remove __file__ temporarily so _resolve_script_path must wait for ASR_SCRIPT_PATH
            orig_file = mod.__dict__.pop("__file__", None)
            try:
                resolved = mod._resolve_script_path(wait_sec=2.0)
            finally:
                if orig_file is not None:
                    mod.__dict__["__file__"] = orig_file
            self.assertEqual(resolved, delayed_path)
        finally:
            t.join(timeout=2.0)
            if prev_script is None:
                os.environ.pop("ASR_SCRIPT_PATH", None)
            else:
                os.environ["ASR_SCRIPT_PATH"] = prev_script


if __name__ == "__main__":
    unittest.main()
