"""Unit and local-FFmpeg integration tests for /colab-video."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
LOCAL_HELPER_PATH = EXAMPLES_DIR / "video_local_helper.py"
CLOUD_ENGINE_PATH = EXAMPLES_DIR / "colab_video_enhance.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeTensor:
    """Minimal 4D NCHW tensor backed by nested Python lists/bytearrays for offline unit tests."""

    def __init__(self, shape: tuple[int, int, int, int], fill: float = 0.5, dtype: str = "float32") -> None:
        self.shape = tuple(int(x) for x in shape)
        self.dtype = dtype
        self.fill = float(fill)
        self.data = [self.fill] * (self.shape[0] * self.shape[1] * self.shape[2] * self.shape[3])

    def _idx(self, b: int, c: int, y: int, x: int) -> int:
        _, C, H, W = self.shape
        return ((b * C + c) * H + y) * W + x

    def to(self, *args, **kwargs):
        dtype = kwargs.get("dtype", self.dtype)
        cloned = _FakeTensor(self.shape, self.fill, dtype=str(dtype))
        cloned.data = list(self.data)
        if hasattr(self, "device"):
            cloned.device = self.device
        return cloned

    def float(self):
        return self.to(dtype="float32")

    def clamp(self, lo: float = 0.0, hi: float = 1.0):
        out = _FakeTensor(self.shape, self.fill, self.dtype)
        out.data = [max(lo, min(hi, v)) for v in self.data]
        return out

    def new_zeros(self, shape):
        return _FakeTensor(tuple(shape), fill=0.0, dtype=self.dtype)

    def __sub__(self, other: "_FakeTensor"):
        out = _FakeTensor(self.shape, 0.0, self.dtype)
        out.data = [a - b for a, b in zip(self.data, other.data)]
        return out

    def abs(self):
        out = _FakeTensor(self.shape, 0.0, self.dtype)
        out.data = [abs(v) for v in self.data]
        return out

    def mean(self):
        val = sum(self.data) / max(1, len(self.data))
        return types.SimpleNamespace(item=lambda: val)

    def __getitem__(self, key):
        assert isinstance(key, tuple) and len(key) == 4
        b_s, c_s, y_s, x_s = key
        B, C, H, W = self.shape
        bs = range(*b_s.indices(B)) if isinstance(b_s, slice) else [b_s]
        cs = range(*c_s.indices(C)) if isinstance(c_s, slice) else [c_s]
        ys = range(*y_s.indices(H)) if isinstance(y_s, slice) else [y_s]
        xs = range(*x_s.indices(W)) if isinstance(x_s, slice) else [x_s]
        out = _FakeTensor((len(bs), len(cs), len(ys), len(xs)), 0.0, self.dtype)
        buf = []
        for b in bs:
            for c in cs:
                for y in ys:
                    for x in xs:
                        buf.append(self.data[self._idx(b, c, y, x)])
        out.data = buf
        return out

    def __setitem__(self, key, value: "_FakeTensor"):
        assert isinstance(key, tuple) and len(key) == 4
        b_s, c_s, y_s, x_s = key
        B, C, H, W = self.shape
        bs = list(range(*b_s.indices(B))) if isinstance(b_s, slice) else [b_s]
        cs = list(range(*c_s.indices(C))) if isinstance(c_s, slice) else [c_s]
        ys = list(range(*y_s.indices(H))) if isinstance(y_s, slice) else [y_s]
        xs = list(range(*x_s.indices(W))) if isinstance(x_s, slice) else [x_s]
        for bi, b in enumerate(bs):
            for ci, c in enumerate(cs):
                for yi, y in enumerate(ys):
                    for xi, x in enumerate(xs):
                        self.data[self._idx(b, c, y, x)] = value.data[value._idx(bi, ci, yi, xi)]


class LocalVideoHelperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_module("video_local_helper_under_test", LOCAL_HELPER_PATH)
        self.ffmpeg_bin, self.ffprobe_bin = self.mod.find_ffmpeg_binaries()
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="colab_video_local_test_"))
        self.sample_mp4 = self.tmp_dir / "sample_128x72.mp4"
        self._make_synthetic_video(self.sample_mp4, duration=1.5, width=128, height=72, fps=24, with_audio=True)

    def tearDown(self) -> None:
        for attempt in range(5):
            try:
                if self.tmp_dir.exists():
                    shutil.rmtree(self.tmp_dir)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.15)

    def _make_synthetic_video(
        self,
        out_path: Path,
        *,
        duration: float = 1.5,
        width: int = 128,
        height: int = 72,
        fps: int = 24,
        with_audio: bool = True,
    ) -> None:
        cmd = [
            self.ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size={width}x{height}:rate={fps}:duration={duration}",
        ]
        if with_audio:
            cmd.extend(["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={duration}"])
        cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p"])
        if with_audio:
            cmd.extend(["-c:a", "aac", "-shortest"])
        cmd.append(str(out_path))
        proc = subprocess.run(cmd, capture_output=True)
        self.assertEqual(proc.returncode, 0, f"Failed generating test mp4: {proc.stderr!r}")

    def test_parse_tasks_all_seven_subsets_and_validation(self) -> None:
        expected = {
            "denoise": ["denoise"],
            "sr": ["sr"],
            "vfi": ["vfi"],
            "denoise,sr": ["denoise", "sr"],
            "sr+denoise": ["denoise", "sr"],
            "vfi,dn": ["denoise", "vfi"],
            "interp upscale": ["sr", "vfi"],
            "vfi,sr,denoise": ["denoise", "sr", "vfi"],
            "all": ["denoise", "sr", "vfi"],
        }
        for spec, want in expected.items():
            self.assertEqual(self.mod.parse_tasks(spec), want)

        for bad in ("", "   ", "upscale,unknown"):
            with self.assertRaises(ValueError):
                self.mod.parse_tasks(bad)

    def test_probe_classify_fallback_and_override(self) -> None:
        # 1. Explicit override respected
        res_override = self.mod.probe_and_classify(
            self.sample_mp4,
            tasks_spec="sr,vfi",
            requested_scene="anime",
            scale=2,
        )
        self.assertTrue(res_override["ok"])
        self.assertEqual(res_override["scene"]["effective_scene"], "anime")
        self.assertEqual(res_override["models"]["sr_model"], "RealESRGAN_x4plus_anime_6B")
        self.assertIsNone(res_override["models"]["denoise_model"])

        # 2. Ambiguous / low-confidence frames fall back to 'general'
        ambiguous_metrics = [
            {
                "luma_mean": 75.0,
                "dark_ratio": 0.36,
                "flat_ratio": 0.41,
                "sat_high_ratio": 0.15,
                "hv_edge_ratio": 0.055,
                "diag_edge_ratio": 0.02,
                "noise_score": 6.0,
            }
        ]
        # Force sampling to return ambiguous scores that fail the 0.65 / 0.12 confidence gate
        with patch.object(self.mod, "_analyze_rgb24_frame", return_value=ambiguous_metrics[0]):
            res_auto = self.mod.probe_and_classify(
                self.sample_mp4,
                tasks_spec="denoise,sr,vfi",
                requested_scene="auto",
            )
        self.assertEqual(res_auto["scene"]["detected_scene"], "general")
        self.assertTrue(res_auto["scene"]["fallback_to_general"])

    def test_split_direct_chunked_resume_and_corrupt_guard(self) -> None:
        # Direct mode for small clip
        job_direct = self.tmp_dir / "job_direct"
        res_dir = self.mod.split_video(
            video_path=self.sample_mp4,
            job_dir=job_direct,
            tasks_spec="sr",
            requested_scene="general",
        )
        self.assertEqual(res_dir["manifest"]["transfer_mode"], "direct")
        self.assertEqual(len(res_dir["manifest"]["chunks"]), 1)

        # Chunked mode + resume preserving 'done' status
        job_chunked = self.tmp_dir / "job_chunked"
        res_chk = self.mod.split_video(
            video_path=self.sample_mp4,
            job_dir=job_chunked,
            tasks_spec="denoise,sr,vfi",
            requested_scene="general",
            chunk_sec=0.8,
            force_chunk=True,
        )
        mpath = Path(res_chk["manifest_path"])
        chunks = res_chk["manifest"]["chunks"]
        self.assertGreaterEqual(len(chunks), 2)

        self.mod.update_chunk_status(
            mpath,
            chunk_id=chunks[0]["chunk_id"],
            status="done",
            account="free1",
            gpu="T4",
            local_out=chunks[0]["local_in"],
        )
        resumed = self.mod.split_video(
            video_path=self.sample_mp4,
            job_dir=job_chunked,
            tasks_spec="denoise,sr,vfi",
            requested_scene="general",
            chunk_sec=0.8,
            force_chunk=True,
            resume=True,
        )
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["manifest"]["chunks"][0]["status"], "done")
        self.assertEqual(resumed["manifest"]["chunks"][1]["status"], "pending")

        # Corrupt manifest guard: preserves .corrupted backup and refuses silent overwrite
        mpath.write_text("{corrupt json", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.mod.split_video(
                video_path=self.sample_mp4,
                job_dir=job_chunked,
                tasks_spec="denoise,sr,vfi",
                force_chunk=True,
                resume=True,
            )
        backups = list(job_chunked.glob("manifest.json.*.corrupted"))
        self.assertEqual(len(backups), 1)

    def test_plan_shards_dynamic_free_pro_and_new_accounts(self) -> None:
        job_dir = self.tmp_dir / "job_shards"
        res = self.mod.split_video(
            video_path=self.sample_mp4,
            job_dir=job_dir,
            tasks_spec="denoise,sr,vfi",
            requested_scene="general",
            chunk_sec=0.5,
            force_chunk=True,
        )
        mpath = Path(res["manifest_path"])
        # Ensure at least 4 chunks
        self.assertGreaterEqual(len(res["manifest"]["chunks"]), 3)

        accounts_payload = {
            "ok": True,
            "accounts": [
                {"account": "free_1", "tier": "free", "ccu_balance": 0.0, "has_token": True, "is_default": True, "cooldowns": {}},
                {"account": "pro_1", "tier": "pro", "ccu_balance": 95.0, "has_token": True, "is_default": False, "cooldowns": {}},
                {"account": "new_added", "tier": "free", "ccu_balance": 0.0, "has_token": True, "is_default": False, "cooldowns": {}},
                {"account": "cooled_out", "tier": "pro", "ccu_balance": 50.0, "has_token": True, "cooldowns": {"GPU": "2099-01-01T00:00:00+00:00"}},
                {"account": "no_tok", "tier": "free", "ccu_balance": 0.0, "has_token": False, "cooldowns": {}},
            ],
        }
        planned = self.mod.plan_shards(mpath, accounts_payload, prefer_a100=False)
        by_acc = {a["account"]: a for a in planned["assignments"]}
        self.assertIn("pro_1", by_acc)
        self.assertIn("free_1", by_acc)
        self.assertEqual(by_acc["pro_1"]["gpu"], "L4")
        self.assertEqual(by_acc["free_1"]["gpu"], "T4")
        self.assertNotIn("cooled_out", by_acc)
        self.assertNotIn("no_tok", by_acc)
        self.assertEqual(sum(a["chunk_count"] for a in planned["assignments"]), len(res["manifest"]["chunks"]))
        self.assertEqual(planned["teardown_policy"]["immediate_stop_accounts"], ["pro_1"])
        self.assertIn("free_1", planned["teardown_policy"]["optional_keep_accounts"])

        # Low-CCU Pro must be warned & downgraded from A100 -> L4 unless allow_low_ccu=True
        low_payload = {
            "ok": True,
            "accounts": [
                {"account": "free_1", "tier": "free", "ccu_balance": 0.0, "has_token": True, "is_default": True, "cooldowns": {}},
                {"account": "pro_low", "tier": "pro", "ccu_balance": 10.0, "has_token": True, "is_default": False, "cooldowns": {}},
            ],
        }
        low_plan = self.mod.plan_shards(mpath, low_payload, prefer_a100=True)
        low_by_acc = {a["account"]: a for a in low_plan["assignments"]}
        self.assertEqual(low_by_acc["pro_low"]["gpu"], "L4")
        self.assertTrue(any("Downgraded 'pro_low'" in w for w in low_plan["warnings"]))

    def test_merge_concat_audio_copy_fallback_and_handle_release(self) -> None:
        job_dir = self.tmp_dir / "job_merge"
        res = self.mod.split_video(
            video_path=self.sample_mp4,
            job_dir=job_dir,
            tasks_spec="sr,vfi",
            requested_scene="general",
            chunk_sec=0.8,
            force_chunk=True,
        )
        mpath = Path(res["manifest_path"])
        chunks = res["manifest"]["chunks"]
        # Mark each chunk done pointing to its own video-only input chunk + actual cloud meta
        actual_meta = {
            "models": {
                "denoise_model": "ffmpeg_hqdn3d",
                "sr_model": "realesr-general-x4v3",
                "vfi_model": "rife_v4_25",
            },
            "encoder_used": "h264_nvenc",
        }
        for c in chunks:
            shutil.copy2(c["local_in"], c["local_out"])
            self.mod.update_chunk_status(
                mpath,
                chunk_id=c["chunk_id"],
                status="done",
                account="free_1",
                gpu="T4",
                local_out=c["local_out"],
                meta=actual_meta,
            )

        out_mp4 = self.tmp_dir / "merged_final.mp4"
        merged = self.mod.merge_video(mpath, output_path=out_mp4)
        self.assertTrue(merged["ok"])
        self.assertTrue(out_mp4.is_file())
        self.assertTrue(merged["output_media"]["has_audio"])
        self.assertEqual(merged["models"]["sr_model"], "realesr-general-x4v3")
        self.assertEqual(merged["encoders_used"], ["h264_nvenc"])
        report_md_text = Path(merged["report_md"]).read_text(encoding="utf-8")
        self.assertIn("realesr-general-x4v3", report_md_text)
        self.assertIn("h264_nvenc", report_md_text)
        self.assertTrue(Path(merged["report_json"]).is_file())

        # Windows file-lock release verification: immediate open(r+b) and delete must succeed without WinError 32
        with open(out_mp4, "r+b"):
            pass
        out_mp4.unlink()
        self.assertFalse(out_mp4.exists())


class CloudVideoEngineOfflineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mod = _load_module("colab_video_enhance_under_test", CLOUD_ENGINE_PATH)
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="colab_video_cloud_test_"))
        self.models_dir = self.tmp_dir / "models"
        self.out_dir = self.tmp_dir / "out"
        self.in_dir = self.tmp_dir / "in"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.in_dir.mkdir(parents=True, exist_ok=True)

        self.spandrel_loads = 0
        self.rife_loads = 0
        test_case = self

        class FakeCuda:
            @staticmethod
            def is_available() -> bool:
                return True

            @staticmethod
            def get_device_name(_idx: int = 0) -> str:
                return "Tesla T4"

            @staticmethod
            def get_device_properties(_idx: int = 0):
                return types.SimpleNamespace(total_memory=15 * (1024 ** 3))

            @staticmethod
            def reset_peak_memory_stats() -> None:
                return None

            @staticmethod
            def max_memory_allocated() -> int:
                return 640 * 1024 * 1024

            @staticmethod
            def empty_cache() -> None:
                return None

        def _fake_pad(tensor: _FakeTensor, pad_tuple, mode="reflect"):
            pad_left, pad_right, pad_top, pad_bottom = pad_tuple
            B, C, H, W = tensor.shape
            return _FakeTensor((B, C, H + pad_top + pad_bottom, W + pad_left + pad_right), tensor.fill, tensor.dtype)

        def _fake_interpolate(tensor: _FakeTensor, size, mode="bicubic", align_corners=False, antialias=True):
            B, C, _, _ = tensor.shape
            return _FakeTensor((B, C, int(size[0]), int(size[1])), tensor.fill, tensor.dtype)

        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = FakeCuda  # type: ignore[attr-defined]
        fake_torch.uint8 = "uint8"  # type: ignore[attr-defined]
        fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_torch.nn = types.SimpleNamespace(  # type: ignore[attr-defined]
            functional=types.SimpleNamespace(pad=_fake_pad, interpolate=_fake_interpolate)
        )

        class FakeTorchModel:
            def __init__(self, scale: int) -> None:
                self.scale = scale

            def eval(self):
                return self

            def to(self, _dev):
                return self

            def half(self):
                return self

            def parameters(self):
                return iter([types.SimpleNamespace(dtype="float16")])

            def __call__(self, tensor: _FakeTensor):
                B, C, H, W = tensor.shape
                return _FakeTensor((B, C, H * self.scale, W * self.scale), tensor.fill, tensor.dtype)

        class FakeModelLoader:
            def load_from_file(self, path_str: str):
                test_case.spandrel_loads += 1
                scale = 1 if "scunet" in path_str else (2 if "x2plus" in path_str else 4)
                return types.SimpleNamespace(
                    model=FakeTorchModel(scale),
                    scale=scale,
                    supports_half=True,
                )

        fake_spandrel = types.ModuleType("spandrel")
        fake_spandrel.ModelLoader = FakeModelLoader  # type: ignore[attr-defined]
        fake_hf = types.ModuleType("huggingface_hub")
        fake_hf.hf_hub_download = lambda **kwargs: str(self.tmp_dir / "fake.zip")  # type: ignore[attr-defined]
        fake_einops = types.ModuleType("einops")

        self.fake_torch = fake_torch
        self.fake_modules = {
            "torch": fake_torch,
            "spandrel": fake_spandrel,
            "huggingface_hub": fake_hf,
            "einops": fake_einops,
        }
        self._clear_cache()

    def tearDown(self) -> None:
        self._clear_cache()
        for attempt in range(5):
            try:
                if self.tmp_dir.exists():
                    shutil.rmtree(self.tmp_dir)
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(0.15)

    @staticmethod
    def _clear_cache() -> None:
        main_mod = sys.modules.get("__main__")
        if main_mod is not None and hasattr(main_mod, "_COLAB_VIDEO_MODEL_CACHE"):
            delattr(main_mod, "_COLAB_VIDEO_MODEL_CACHE")

    def test_vram_auto_tile_sizes(self) -> None:
        self.assertEqual(self.mod.select_tile_size(40.0, model_kind="sr"), 1024)
        self.assertEqual(self.mod.select_tile_size(24.0, model_kind="sr"), 640)
        self.assertEqual(self.mod.select_tile_size(15.0, model_kind="sr"), 512)
        self.assertEqual(self.mod.select_tile_size(15.0, model_kind="denoise"), 384)
        self.assertEqual(self.mod.select_tile_size(8.0, model_kind="sr"), 256)
        self.assertEqual(self.mod.select_tile_size(15.0, model_kind="sr", explicit_tile=320), 320)

    def test_run_tiled_model_shape_and_multiple_of_64(self) -> None:
        class ScunetLike:
            def parameters(self):
                return iter([types.SimpleNamespace(dtype="float32")])

            def __call__(self, tensor: _FakeTensor):
                # Enforce multiple_of=64 inside fake model
                self.last_shape = tensor.shape
                assert tensor.shape[2] % 64 == 0 and tensor.shape[3] % 64 == 0
                return tensor

        class SrLike:
            def parameters(self):
                return iter([types.SimpleNamespace(dtype="float32")])

            def __call__(self, tensor: _FakeTensor):
                B, C, H, W = tensor.shape
                return _FakeTensor((B, C, H * 2, W * 2), tensor.fill, tensor.dtype)

        inp = _FakeTensor((1, 3, 130, 210), 0.5)
        dn_out = self.mod.run_tiled_model(
            ScunetLike(),
            inp,
            scale=1,
            tile_size=128,
            tile_pad=16,
            multiple_of=64,
            torch_mod=self.fake_torch,
        )
        self.assertEqual(dn_out.shape, (1, 3, 130, 210))

        sr_out = self.mod.run_tiled_model(
            SrLike(),
            inp,
            scale=2,
            tile_size=128,
            tile_pad=16,
            multiple_of=4,
            torch_mod=self.fake_torch,
        )
        self.assertEqual(sr_out.shape, (1, 3, 260, 420))

    def test_vfi_schedule_and_scene_cut_protection(self) -> None:
        out_fps_2x, sched_2x = self.mod.compute_vfi_schedule(4, 24.0, vfi_mult=2)
        self.assertEqual(out_fps_2x, 48.0)
        self.assertEqual(len(sched_2x), 7)

        out_fps_60, sched_60 = self.mod.compute_vfi_schedule(24, 24.0, target_fps=60.0)
        self.assertEqual(out_fps_60, 60.0)
        self.assertEqual(len(sched_60), 60)

        calls = []

        class FakeRife:
            def inference(self, p0, p1, timestep=0.5, scale=1.0):
                calls.append((timestep, scale))
                return _FakeTensor(p0.shape, fill=0.5)

        f0 = _FakeTensor((1, 3, 64, 64), fill=0.05)
        f1_cut = _FakeTensor((1, 3, 64, 64), fill=0.95)
        f1_smooth = _FakeTensor((1, 3, 64, 64), fill=0.10)

        # Scene cut: diff=0.90 > 0.22 -> skips RIFE inference
        res_cut = self.mod.rife_interpolate_pair(
            FakeRife(),
            f0,
            f1_cut,
            timestep=0.4,
            rife_scale=1.0,
            scene_thresh=0.22,
            torch_mod=self.fake_torch,
        )
        self.assertEqual(len(calls), 0)
        self.assertIs(res_cut, f0)

        # Smooth motion: diff=0.05 <= 0.22 -> runs RIFE inference
        _ = self.mod.rife_interpolate_pair(
            FakeRife(),
            f0,
            f1_smooth,
            timestep=0.5,
            rife_scale=1.0,
            scene_thresh=0.22,
            torch_mod=self.fake_torch,
        )
        self.assertEqual(len(calls), 1)

    def test_setup_warms_cache_and_cleans_env(self) -> None:
        fake_weight = self.models_dir / "RealESRGAN_x2plus.pth"
        fake_weight.write_bytes(b"FAKEPTH" * 300)
        fake_scunet = self.models_dir / "scunet_color_real_psnr.pth"
        fake_scunet.write_bytes(b"FAKEPTH" * 300)

        def _fake_ensure_rife(mdir: Path):
            tlog = mdir / "rife_v4_25" / "train_log"
            tlog.mkdir(parents=True, exist_ok=True)
            (tlog / "flownet.pkl").write_bytes(b"PKL")
            (tlog / "IFNet_HDv3.py").write_text("", encoding="utf-8")
            (tlog / "RIFE_HDv3.py").write_text(
                "class Model:\n"
                "    def load_model(self, p, r): pass\n"
                "    def eval(self): pass\n"
                "    def device(self): pass\n",
                encoding="utf-8",
            )
            return mdir / "rife_v4_25"

        buf = io.StringIO()
        env = {
            "VIDEO_MODE": "setup",
            "VIDEO_TASKS": "denoise,sr,vfi",
            "VIDEO_SCENE": "general",
            "VIDEO_SCALE": "2",
            "VIDEO_MODELS_DIR": str(self.models_dir),
            "VIDEO_OUT_DIR": str(self.out_dir),
            "VIDEO_MANAGED_IN_DIR": str(self.in_dir),
        }
        with patch.dict(sys.modules, self.fake_modules), patch.dict(os.environ, env, clear=False), patch.object(
            self.mod, "ensure_rife_weights", side_effect=_fake_ensure_rife
        ), patch.object(
            self.mod, "select_video_encoder", return_value=("h264_nvenc", ["-c:v", "h264_nvenc"])
        ), contextlib.redirect_stdout(buf):
            self.mod.main()

        out = buf.getvalue()
        self.assertIn("=== COLAB_VIDEO_SETUP_READY ===", out)
        # Subsequent load hits cache without reloading
        _, _, _, hit = self.mod.load_spandrel_model("RealESRGAN_x2plus", self.models_dir, "cuda:0", self.fake_torch)
        self.assertTrue(hit)
        self.assertEqual(self.spandrel_loads, 2)
        # Consumed env keys cleaned up in finally
        self.assertNotIn("VIDEO_MODE", os.environ)
        self.assertNotIn("VIDEO_TASKS", os.environ)

    def test_start_status_stop_lifecycle(self) -> None:
        in_file = self.in_dir / "clip.mp4"
        in_file.write_bytes(b"MP4")
        fake_script = self.tmp_dir / "worker_script.py"
        fake_script.write_text("print('ok')\n", encoding="utf-8")

        fake_proc = types.SimpleNamespace(pid=424242)
        start_buf = io.StringIO()
        env_start = {
            "VIDEO_MODE": "start",
            "VIDEO_INPUT": str(in_file),
            "VIDEO_TASKS": "sr",
            "VIDEO_OUT_DIR": str(self.out_dir),
            "VIDEO_SCRIPT_PATH": str(fake_script),
        }
        with patch.dict(os.environ, env_start, clear=False), patch.object(
            subprocess, "Popen", return_value=fake_proc
        ), contextlib.redirect_stdout(start_buf):
            self.mod.main()

        self.assertIn("=== COLAB_VIDEO_STARTED ===", start_buf.getvalue())
        status_json = json.loads((self.out_dir / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status_json["pid"], 424242)
        self.assertEqual(status_json["state"], "starting")

        status_buf = io.StringIO()
        with patch.dict(os.environ, {"VIDEO_MODE": "status", "VIDEO_OUT_DIR": str(self.out_dir)}, clear=False), patch.object(
            self.mod, "_pid_is_alive", return_value=True
        ), contextlib.redirect_stdout(status_buf):
            self.mod.main()
        self.assertIn("=== COLAB_VIDEO_STATUS ===", status_buf.getvalue())
        self.assertIn('"pid_alive": true', status_buf.getvalue())

        stop_buf = io.StringIO()
        with patch.dict(os.environ, {"VIDEO_MODE": "stop", "VIDEO_OUT_DIR": str(self.out_dir)}, clear=False), patch.object(
            self.mod, "_pid_is_alive", side_effect=[True, False, False]
        ), patch.object(os, "kill", return_value=None), contextlib.redirect_stdout(stop_buf):
            self.mod.main()
        self.assertIn("=== COLAB_VIDEO_STOPPED ===", stop_buf.getvalue())
        stopped_json = json.loads((self.out_dir / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(stopped_json["state"], "stopped")

    def test_zip_slip_and_reserved_name_protection(self) -> None:
        import zipfile

        # 1. Zip-Slip traversal blocked
        evil_zip = self.tmp_dir / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escape.mp4", b"BAD")
        with self.assertRaises(ValueError):
            self.mod.extract_zip_safely(evil_zip, self.tmp_dir / "ext_evil")

        # 2. Absolute path blocked
        abs_zip = self.tmp_dir / "abs.zip"
        with zipfile.ZipFile(abs_zip, "w") as zf:
            zf.writestr("/etc/passwd.mp4", b"BAD")
        with self.assertRaises(ValueError):
            self.mod.extract_zip_safely(abs_zip, self.tmp_dir / "ext_abs")

        # 3. Windows reserved device name sanitized cleanly
        safe_zip = self.tmp_dir / "reserved.zip"
        with zipfile.ZipFile(safe_zip, "w") as zf:
            zf.writestr("CON.mp4", b"VIDEO1")
            zf.writestr("nested/chunk_0001.mp4", b"VIDEO2")
            zf.writestr("readme.txt", b"IGNORED")
        extracted = self.mod.extract_zip_safely(safe_zip, self.tmp_dir / "ext_safe")
        names = [p.name for p in extracted]
        self.assertEqual(names, ["_CON.mp4", "chunk_0001.mp4"])

    def test_resolve_script_path_handles_concurrent_upload_race(self) -> None:
        import threading

        delayed = self.tmp_dir / "delayed_worker.py"

        def _writer() -> None:
            time.sleep(0.25)
            delayed.write_text("print('ready')\n", encoding="utf-8")

        t = threading.Thread(target=_writer, daemon=True)
        t.start()
        resolved = self.mod._resolve_script_path(str(delayed), wait_sec=2.0)
        t.join(timeout=2.0)
        self.assertEqual(resolved, delayed)

        with self.assertRaises(FileNotFoundError):
            self.mod._resolve_script_path(str(self.tmp_dir / "never_exists.py"), wait_sec=0.3)

    def test_rife_offline_cache_and_log_noise_filtering(self) -> None:
        import zipfile

        # Pre-seed local cached zip + arch files -> zero network calls
        rife_dir = self.models_dir / "rife_v4_25"
        cache_dir = rife_dir / "_hf_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached_zip = cache_dir / "RIFE_v4.25.zip"
        with zipfile.ZipFile(cached_zip, "w") as zf:
            zf.writestr("train_log/flownet.pkl", b"PKL_DATA" * 300)
            zf.writestr("train_log/IFNet_HDv3.py", "# ifnet\n")
            zf.writestr("train_log/RIFE_HDv3.py", "# rife\n")
            zf.writestr("model/warplayer.py", "# warp\n")
            zf.writestr("model/loss.py", "# loss\n")

        def _should_not_download(**kwargs):
            raise AssertionError("hf_hub_download must not be called when local cached zip exists")

        self.fake_modules["huggingface_hub"].hf_hub_download = _should_not_download  # type: ignore[attr-defined]
        with patch.dict(sys.modules, self.fake_modules):
            out_dir = self.mod.ensure_rife_weights(self.models_dir)
        self.assertTrue((out_dir / "train_log" / "flownet.pkl").is_file())

        # Log noise filter strips httpx/HF chatter while preserving useful lines
        log_file = self.out_dir / "worker.log"
        log_file.write_text(
            "INFO:httpx:HTTP Request: GET https://huggingface.co/...\n"
            "WARNING:huggingface_hub.utils._http:Unauthenticated requests to the HF Hub\n"
            "[video] rendering frame 100/200\n",
            encoding="utf-8",
        )
        tail = self.mod._tail_lines(log_file, 10)
        self.assertEqual(tail, ["[video] rendering frame 100/200"])

    def test_worker_one_shot_batch_zip_queue_and_cleanup(self) -> None:
        import zipfile

        batch_zip = self.in_dir / "chunks.zip"
        with zipfile.ZipFile(batch_zip, "w") as zf:
            zf.writestr("chunk_0001.mp4", b"MP4_1")
            zf.writestr("chunk_0002.mp4", b"MP4_2")

        cfg_file = self.out_dir / "job_config.json"
        cfg = {
            "input_path": str(batch_zip),
            "output_path": str(self.out_dir / "enhanced.mp4"),
            "out_dir": str(self.out_dir),
            "models_dir": str(self.models_dir),
            "managed_in_dir": str(self.in_dir),
            "tasks": ["sr"],
            "scene": "general",
            "quality": "fast",
            "scale": 2,
            "models": {"sr_model": "realesr-general-x4v3"},
            "vfi_mult": 2,
            "target_fps": None,
            "scene_thresh": 0.22,
            "keep_audio": False,
            "cleanup_input": True,
            "codec": "h264",
            "crf": 18,
            "tile_size": 0,
            "tile_pad": 32,
        }
        cfg_file.write_text(json.dumps(cfg), encoding="utf-8")

        processed: list[str] = []

        def _fake_pipeline(item_cfg, status_cb=None):
            inp = Path(item_cfg["input_path"])
            outp = Path(item_cfg["output_path"])
            processed.append(inp.name)
            if status_cb:
                status_cb({"state": "running", "progress_pct": 50.0, "proc_fps": 1.0, "eta_sec": 5.0})
            outp.write_bytes(b"ENHANCED")
            return {"ok": True, "output_path": str(outp)}

        buf = io.StringIO()
        env = {"VIDEO_MODE": "worker", "VIDEO_JOB_CONFIG": str(cfg_file)}
        with patch.dict(sys.modules, self.fake_modules), patch.dict(os.environ, env, clear=False), patch.object(
            self.mod, "_run_enhancement_pipeline", side_effect=_fake_pipeline
        ), contextlib.redirect_stdout(buf):
            self.mod.main()

        self.assertEqual(processed, ["chunk_0001.mp4", "chunk_0002.mp4"])
        status_data = json.loads((self.out_dir / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status_data["state"], "done")
        self.assertEqual(status_data["stage"], "completed")
        self.assertEqual(status_data["total_items"], 2)
        self.assertEqual(status_data["completed_items"], 2)
        self.assertEqual(len(status_data["completed_outputs"]), 2)
        # Managed zip and temporary extraction directory cleaned up
        self.assertFalse(batch_zip.exists())
        self.assertEqual(list(self.out_dir.glob(".zip_extract_*")), [])

    def test_nvenc_probe_uses_256x256_async_writer_and_rife_fp16_amp(self) -> None:
        # 1. NVENC probe must use >= 256x256 (never 64x64) so Turing/Ada NVENC does not reject it
        captured_cmd: list[str] = []

        def _fake_run(cmd, capture_output=True):
            captured_cmd.extend(cmd)
            return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

        with patch.object(subprocess, "run", side_effect=_fake_run):
            enc_name, enc_args = self.mod.select_video_encoder("ffmpeg", "h264", 18)
        self.assertEqual(enc_name, "h264_nvenc")
        self.assertIn("color=c=black:s=256x256:d=0.1", captured_cmd)
        self.assertIn("h264_nvenc", enc_args)

        # 2. _AsyncPipeWriter writes in strict FIFO order and surfaces stream errors
        class CaptureStream:
            def __init__(self) -> None:
                self.chunks: list[bytes] = []
                self.closed = False

            def write(self, data: bytes) -> int:
                self.chunks.append(data)
                return len(data)

            def close(self) -> None:
                self.closed = True

        sink = CaptureStream()
        writer = self.mod._AsyncPipeWriter(sink, maxsize=2)
        for chunk in (b"AAA", b"BBB", b"CCC"):
            writer.write(chunk)
        writer.close()
        self.assertTrue(sink.closed)
        self.assertEqual(b"".join(sink.chunks), b"AAABBBCCC")

        class BrokenStream:
            closed = False

            def write(self, _data):
                raise BrokenPipeError("encoder died")

            def close(self):
                self.closed = True

        bad_writer = self.mod._AsyncPipeWriter(BrokenStream(), maxsize=1)
        bad_writer.write(b"X")
        with self.assertRaises(BrokenPipeError):
            bad_writer.close()

        # 3. RIFE uses torch.amp.autocast('cuda', dtype=float16) on CUDA tensors and falls back cleanly on error
        amp_calls: list[tuple[str, object]] = []

        @contextlib.contextmanager
        def _fake_autocast(dev_type, dtype=None):
            amp_calls.append((dev_type, dtype))
            yield

        self.fake_torch.float16 = "float16"  # type: ignore[attr-defined]
        self.fake_torch.amp = types.SimpleNamespace(autocast=_fake_autocast)  # type: ignore[attr-defined]

        f0 = _FakeTensor((1, 3, 64, 64), fill=0.2)
        f1 = _FakeTensor((1, 3, 64, 64), fill=0.25)
        f0.device = types.SimpleNamespace(type="cuda")  # type: ignore[attr-defined]
        f1.device = types.SimpleNamespace(type="cuda")  # type: ignore[attr-defined]

        orig_pad = self.fake_torch.nn.functional.pad

        def _cuda_pad(tensor, pad_tuple, mode="reflect"):
            out = orig_pad(tensor, pad_tuple, mode=mode)
            out.device = getattr(tensor, "device", types.SimpleNamespace(type="cpu"))
            return out

        self.fake_torch.nn.functional.pad = _cuda_pad
        try:
            class FakeRife:
                def inference(self, p0, p1, timestep=0.5, scale=1.0):
                    return _FakeTensor(p0.shape, fill=0.22)

            out = self.mod.rife_interpolate_pair(
                FakeRife(),
                f0,
                f1,
                timestep=0.5,
                rife_scale=1.0,
                scene_thresh=0.22,
                torch_mod=self.fake_torch,
            )
            self.assertEqual(out.shape, (1, 3, 64, 64))
            self.assertEqual(amp_calls, [("cuda", "float16")])
        finally:
            self.fake_torch.nn.functional.pad = orig_pad


if __name__ == "__main__":
    unittest.main()
