#!/usr/bin/env python3
"""
vocal-coach 声乐指导前处理脚本：
1. 将用户录音（及可选的原唱参考音视频）统一解码为 44.1kHz 24-bit 立体声 WAV
2. 若输入含伴奏，使用离线 GPU Mel-Band RoFormer 双阶段提取纯净主唱干声（user_lead.wav）
   - 内置 NUMBA_CACHE_DIR 沙盒防卡死补丁
   - 内置本地模型直读与 CPU->CUDA 安全加载补丁（无外网请求、避免加载卡死）
   - 同进程顺序复用 GPU 模型，避免二次冷启动
3. 按固定时长（默认 70s）自动切分干声 MP3 片段，供多模态模型逐段原声精听挑刺
"""

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path


STAGE1_MODEL = "mel_band_roformer_vocals_becruily.ckpt"
STAGE1_YAML = "config_mel_band_roformer_vocals_becruily.yaml"
STAGE2_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
STAGE2_YAML = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml"
TARGET_SR = 44100


def resolve_default_model_dir() -> Path:
    """按优先级解析模型目录：环境变量 -> 上级 config.json -> ~/.vocal-coach/models。"""
    env_dir = os.environ.get("VOCAL_COACH_MODEL_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    cfg_path = Path(__file__).resolve().parent.parent / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("model_dir"):
                return Path(cfg["model_dir"]).expanduser().resolve()
        except Exception:
            pass
    return (Path.home() / ".vocal-coach" / "models").resolve()


def configure_sandbox_env(work_dir: Path) -> None:
    """将 numba/tempfile 缓存导向可写工作目录，避免在只读目录或沙盒内导入 librosa 卡死。"""
    cache_dir = work_dir / "numba_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    os.environ["TMP"] = str(cache_dir)
    os.environ["TEMP"] = str(cache_dir)


def run_ffmpeg_decode(src: Path, dst: Path, sr: int = TARGET_SR) -> float:
    """用 ffmpeg 解码任意音视频为 44.1kHz 24-bit 立体声 WAV，并返回时长（秒）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-i", str(src),
        "-vn", "-ac", "2", "-ar", str(sr),
        "-c:a", "pcm_s24le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)
    import soundfile as sf
    info = sf.info(str(dst))
    return float(info.duration)


def export_listening_clips(wav_path: Path, clips_dir: Path, prefix: str, clip_sec: int = 70) -> list[dict]:
    """将干声按 clip_sec 秒切分为 192kbps MP3，供多模态原声精听。"""
    import soundfile as sf
    clips_dir.mkdir(parents=True, exist_ok=True)
    dur = float(sf.info(str(wav_path)).duration)
    clips = []
    start = 0
    while start < dur - 0.5:
        end = min(int(math.ceil(dur)), start + clip_sec)
        out_mp3 = clips_dir / f"{prefix}_{start:03d}_{end:03d}.mp3"
        cmd = [
            "ffmpeg", "-y", "-v", "warning",
            "-ss", str(start), "-to", str(end),
            "-i", str(wav_path),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_mp3),
        ]
        subprocess.run(cmd, check=True)
        clips.append({
            "path": str(out_mp3),
            "start_s": start,
            "end_s": end,
        })
        start += clip_sec
    return clips


def find_stem_file(files: list[str], out_dir: Path, keywords: tuple[str, ...]) -> Path:
    for f in files:
        name_l = os.path.basename(f).lower()
        if any(k in name_l for k in keywords):
            p = Path(f)
            return p if p.is_absolute() else (out_dir / p)
    raise FileNotFoundError(f"未在分离输出中找到匹配 {keywords} 的文件: {files}")


def run_offline_roformer_pipeline(
    user_wav: Path,
    ref_wav: Path | None,
    stems_dir: Path,
    model_dir: Path,
    overlap: int = 2,
    batch_size: int = 2,
) -> dict:
    """使用本地缓存的 Mel-Band RoFormer 双阶段模型在 GPU 上分离纯净主唱干声。"""
    for fname in (STAGE1_MODEL, STAGE1_YAML, STAGE2_MODEL, STAGE2_YAML):
        p = model_dir / fname
        if not p.exists():
            raise FileNotFoundError(
                f"缺少本地模型文件: {p}\n"
                f"请运行 `python install.py --download-missing-models` 或将模型放入 {model_dir}"
            )

    import torch
    import audio_separator.separator.roformer.roformer_loader as rl
    from audio_separator.separator import Separator

    # 先 CPU 加载权重再迁移至 CUDA，规避部分环境下 GPU 直接 load 卡顿问题
    rl._is_dml_device = lambda d: True

    yaml_map = {
        STAGE1_MODEL: STAGE1_YAML,
        STAGE2_MODEL: STAGE2_YAML,
    }

    class OfflineSeparator(Separator):
        def preload_onnxruntime_dependencies(self):
            return None

        def download_model_files(self, model_filename):
            if model_filename not in yaml_map:
                raise ValueError(f"不支持的离线模型: {model_filename}")
            return (
                model_filename,
                "MDXC",
                model_filename,
                str(model_dir / model_filename),
                yaml_map[model_filename],
            )

    raw_dir = stems_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cuda_ok = torch.cuda.is_available()
    print(f"[prep] PyTorch CUDA 可用: {cuda_ok}", flush=True)

    sep = OfflineSeparator(
        log_level=logging.WARNING,
        model_file_dir=str(model_dir),
        output_dir=str(raw_dir),
        output_format="WAV",
        normalization_threshold=0.99,
        amplification_threshold=0.0,
        use_autocast=cuda_ok,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": batch_size,
            "overlap": overlap,
            "pitch_shift": 0,
        },
    )

    result = {}

    # ===== 阶段 1：分离总人声与伴奏 =====
    print(f"[prep] Stage 1 加载模型: {STAGE1_MODEL}", flush=True)
    sep.load_model(STAGE1_MODEL)

    print(f"[prep] Stage 1 分离用户录音: {user_wav.name}", flush=True)
    u_s1_files = sep.separate(str(user_wav))
    u_voc_src = find_stem_file(u_s1_files, raw_dir, ("(vocals)",))
    u_inst_src = find_stem_file(u_s1_files, raw_dir, ("(instrumental)", "(other)"))
    u_voc_dst = stems_dir / "user_vocals.wav"
    u_inst_dst = stems_dir / "user_inst.wav"
    shutil.move(str(u_voc_src), str(u_voc_dst))
    shutil.move(str(u_inst_src), str(u_inst_dst))
    result["user_vocals"] = str(u_voc_dst)
    result["user_inst"] = str(u_inst_dst)

    ref_voc_dst = None
    if ref_wav is not None:
        print(f"[prep] Stage 1 分离原唱参考: {ref_wav.name}", flush=True)
        r_s1_files = sep.separate(str(ref_wav))
        r_voc_src = find_stem_file(r_s1_files, raw_dir, ("(vocals)",))
        r_inst_src = find_stem_file(r_s1_files, raw_dir, ("(instrumental)", "(other)"))
        ref_voc_dst = stems_dir / "orig_vocals.wav"
        ref_inst_dst = stems_dir / "orig_inst.wav"
        shutil.move(str(r_voc_src), str(ref_voc_dst))
        shutil.move(str(r_inst_src), str(ref_inst_dst))
        result["orig_vocals"] = str(ref_voc_dst)
        result["orig_inst"] = str(ref_inst_dst)

    # ===== 阶段 2：分离纯主唱（剥离伴唱/和声）=====
    print(f"[prep] Stage 2 加载模型: {STAGE2_MODEL}", flush=True)
    sep.load_model(STAGE2_MODEL)

    print("[prep] Stage 2 提纯用户主唱...", flush=True)
    u_s2_files = sep.separate(str(u_voc_dst))
    u_lead_src = find_stem_file(u_s2_files, raw_dir, ("(vocals)",))
    u_back_src = find_stem_file(u_s2_files, raw_dir, ("(instrumental)", "(other)"))
    u_lead_dst = stems_dir / "user_lead.wav"
    u_back_dst = stems_dir / "user_backing.wav"
    shutil.move(str(u_lead_src), str(u_lead_dst))
    shutil.move(str(u_back_src), str(u_back_dst))
    result["user_lead"] = str(u_lead_dst)
    result["user_backing"] = str(u_back_dst)

    if ref_voc_dst is not None:
        print("[prep] Stage 2 提纯原唱主唱...", flush=True)
        r_s2_files = sep.separate(str(ref_voc_dst))
        r_lead_src = find_stem_file(r_s2_files, raw_dir, ("(vocals)",))
        r_back_src = find_stem_file(r_s2_files, raw_dir, ("(instrumental)", "(other)"))
        r_lead_dst = stems_dir / "orig_lead.wav"
        r_back_dst = stems_dir / "orig_backing.wav"
        shutil.move(str(r_lead_src), str(r_lead_dst))
        shutil.move(str(r_back_src), str(r_back_dst))
        result["orig_lead"] = str(r_lead_dst)
        result["orig_backing"] = str(r_back_dst)

    shutil.rmtree(raw_dir, ignore_errors=True)
    return result


def main() -> int:
    default_model_dir = resolve_default_model_dir()
    parser = argparse.ArgumentParser(description="vocal-coach 干声提纯与听审切片准备脚本")
    parser.add_argument("--input", required=True, help="用户翻唱音频路径（支持 mp3/wav/flac/m4a/mp4/mkv 等）")
    parser.add_argument("--out-dir", required=True, help="工作输出目录（建议使用临时 scratch 目录）")
    parser.add_argument("--ref-audio", default=None, help="可选：原唱参考音视频路径（如 on_vocal.mkv / 原曲 mp3）")
    parser.add_argument("--dry-input", action="store_true", help="声明输入已是无伴奏纯净清唱干声，跳过用户人声分离")
    parser.add_argument("--clip-sec", type=int, default=70, help="听审 MP3 切片时长（秒），默认 70")
    parser.add_argument("--model-dir", default=str(default_model_dir), help="audio-separator 模型目录")
    parser.add_argument("--overlap", type=int, default=2, help="RoFormer overlap 参数，默认 2")
    parser.add_argument("--batch-size", type=int, default=2, help="RoFormer batch_size 参数，默认 2")
    args = parser.parse_args()

    user_in = Path(args.input).expanduser().resolve()
    if not user_in.exists():
        print(f"[ERROR] 找不到用户音频文件: {user_in}", file=sys.stderr)
        return 1

    ref_in = Path(args.ref_audio).expanduser().resolve() if args.ref_audio else None
    if ref_in is not None and not ref_in.exists():
        print(f"[ERROR] 找不到原唱参考文件: {ref_in}", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_sandbox_env(out_dir)

    stems_dir = out_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = out_dir / "clips"

    user_wav = out_dir / "user_input.wav"
    print(f"[prep] 解码用户录音 -> {user_wav}", flush=True)
    user_dur = run_ffmpeg_decode(user_in, user_wav)

    ref_wav = None
    ref_dur = None
    if ref_in is not None:
        ref_wav = out_dir / "ref_input.wav"
        print(f"[prep] 解码原唱参考 -> {ref_wav}", flush=True)
        ref_dur = run_ffmpeg_decode(ref_in, ref_wav)

    stems = {}
    if args.dry_input:
        u_lead_dst = stems_dir / "user_lead.wav"
        shutil.copy2(user_wav, u_lead_dst)
        stems["user_lead"] = str(u_lead_dst)
        stems["user_vocals"] = str(u_lead_dst)
        if ref_wav is not None:
            ref_only = run_offline_roformer_pipeline(
                user_wav=ref_wav,
                ref_wav=None,
                stems_dir=stems_dir / "_ref_tmp",
                model_dir=Path(args.model_dir).expanduser().resolve(),
                overlap=args.overlap,
                batch_size=args.batch_size,
            )
            for src_k, dst_name in [
                ("user_vocals", "orig_vocals.wav"),
                ("user_inst", "orig_inst.wav"),
                ("user_lead", "orig_lead.wav"),
                ("user_backing", "orig_backing.wav"),
            ]:
                if src_k in ref_only:
                    dst_p = stems_dir / dst_name
                    shutil.move(ref_only[src_k], str(dst_p))
                    stems[dst_name.replace(".wav", "")] = str(dst_p)
            shutil.rmtree(stems_dir / "_ref_tmp", ignore_errors=True)
    else:
        stems = run_offline_roformer_pipeline(
            user_wav=user_wav,
            ref_wav=ref_wav,
            stems_dir=stems_dir,
            model_dir=Path(args.model_dir).expanduser().resolve(),
            overlap=args.overlap,
            batch_size=args.batch_size,
        )

    print(f"[prep] 切分用户纯主唱听审片段（每段 {args.clip_sec}s）...", flush=True)
    lead_clips = export_listening_clips(Path(stems["user_lead"]), clips_dir, "lead", args.clip_sec)

    manifest = {
        "input_path": str(user_in),
        "input_is_dry": bool(args.dry_input),
        "user_duration_s": round(user_dur, 3),
        "ref_path": str(ref_in) if ref_in else None,
        "ref_duration_s": round(ref_dur, 3) if ref_dur else None,
        "user_wav": str(user_wav),
        "ref_wav": str(ref_wav) if ref_wav else None,
        "stems": stems,
        "listening_clips": lead_clips,
    }
    manifest_path = out_dir / "prep_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[prep] 完成！清单已写入: {manifest_path}", flush=True)
    print(f"[prep] 听审切片共 {len(lead_clips)} 段:", flush=True)
    for c in lead_clips:
        print(f"  - {c['path']} ({c['start_s']}s - {c['end_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
