#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agy-vocal-coach Smart Installer (Zero External Dependencies)

Designed for both Antigravity AI automated installation and interactive CLI use:
1. Detects existing Mel-Band RoFormer models on the user's machine before downloading.
2. Downloads ONLY missing model/config files from official public releases when requested.
3. Detects FFmpeg and GPU-enabled Python (`audio-separator` uv tool env or current Python).
4. Deploys the `vocal-coach` skill + scripts + references + `config.json` to
   `~/.gemini/config/skills/vocal-coach/` (or `--skills-dir`).
5. Provides `--verify` self-check for end-to-end readiness.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent
SKILL_SRC_DIR = REPO_ROOT / "skill"
DEFAULT_SKILLS_DIR = Path.home() / ".gemini" / "config" / "skills" / "vocal-coach"
DEFAULT_MODELS_DIR = Path.home() / ".vocal-coach" / "models"
DEFAULT_OUTPUT_DIR = Path.home() / "VocalCoach"

MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "stage1_ckpt": {
        "filename": "mel_band_roformer_vocals_becruily.ckpt",
        "min_bytes": 500_000_000,
        "urls": [
            "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_vocals_becruily.ckpt",
            "https://huggingface.co/becruily/mel-band-roformer-vocals/resolve/main/mel_band_roformer_vocals_becruily.ckpt",
        ],
    },
    "stage1_yaml": {
        "filename": "config_mel_band_roformer_vocals_becruily.yaml",
        "min_bytes": 500,
        "urls": [
            "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/config_mel_band_roformer_vocals_becruily.yaml",
        ],
    },
    "stage2_ckpt": {
        "filename": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "min_bytes": 500_000_000,
        "urls": [
            "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
            "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        ],
    },
    "stage2_yaml": {
        "filename": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
        "min_bytes": 500,
        "urls": [
            "https://github.com/nomadkaraoke/python-audio-separator/releases/download/model-configs/mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956_config.yaml",
        ],
    },
}

REQUIRED_PACKAGES = ["torch", "audio_separator", "librosa", "soundfile", "numpy", "scipy"]


def is_valid_file(path: Path, min_bytes: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def detect_python_exe(explicit: Optional[str] = None) -> str:
    if explicit:
        return str(Path(explicit).expanduser().resolve())

    # Try uv tool audio-separator environment first
    uv = shutil.which("uv")
    if uv:
        try:
            r = subprocess.run([uv, "tool", "dir"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                tdir = Path(r.stdout.strip())
                cand = (
                    tdir / "audio-separator" / "Scripts" / "python.exe"
                    if platform.system() == "Windows"
                    else tdir / "audio-separator" / "bin" / "python"
                )
                if cand.is_file():
                    return str(cand.resolve())
        except Exception:
            pass

    # Fallback common uv tool location on Windows/Unix
    if platform.system() == "Windows":
        appdata = os.environ.get("APPDATA")
        if appdata:
            cand = Path(appdata) / "uv" / "tools" / "audio-separator" / "Scripts" / "python.exe"
            if cand.is_file():
                return str(cand.resolve())
    else:
        cand = Path.home() / ".local" / "share" / "uv" / "tools" / "audio-separator" / "bin" / "python"
        if cand.is_file():
            return str(cand.resolve())

    return sys.executable


def check_python_deps(python_exe: str) -> Dict[str, object]:
    code = (
        "import importlib.util, json\n"
        f"pkgs = {REQUIRED_PACKAGES!r}\n"
        "res = {p: (importlib.util.find_spec(p) is not None) for p in pkgs}\n"
        "cuda = False\n"
        "if res.get('torch'):\n"
        "    try:\n"
        "        import torch\n"
        "        cuda = bool(torch.cuda.is_available())\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps({'packages': res, 'cuda_available': cuda}))\n"
    )
    try:
        r = subprocess.run([python_exe, "-c", code], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            data = json.loads(r.stdout.strip().splitlines()[-1])
            data["python_exe"] = python_exe
            data["ffmpeg"] = shutil.which("ffmpeg")
            return data
    except Exception as exc:
        return {"python_exe": python_exe, "error": str(exc), "ffmpeg": shutil.which("ffmpeg")}
    return {"python_exe": python_exe, "error": r.stderr.strip(), "ffmpeg": shutil.which("ffmpeg")}


def candidate_model_dirs(extra_dirs: Iterable[str]) -> List[Path]:
    dirs: List[Path] = []
    for d in extra_dirs:
        p = Path(d).expanduser().resolve()
        if p not in dirs:
            dirs.append(p)
    env_dir = os.environ.get("VOCAL_COACH_MODEL_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        if p not in dirs:
            dirs.append(p)
    defaults = [
        DEFAULT_MODELS_DIR,
        Path.home() / ".cache" / "audio-separator-models",
        Path("/tmp/audio-separator-models"),
    ]
    for p in defaults:
        rp = p.expanduser().resolve()
        if rp not in dirs:
            dirs.append(rp)
    return dirs


def detect_models(search_dirs: Iterable[str]) -> Dict[str, object]:
    dirs = candidate_model_dirs(search_dirs)
    found: Dict[str, str] = {}
    missing: List[str] = []

    for key, spec in MODEL_SPECS.items():
        fname = str(spec["filename"])
        min_b = int(spec["min_bytes"])
        hit = None
        for d in dirs:
            cand = d / fname
            if is_valid_file(cand, min_b):
                hit = str(cand.resolve())
                break
        if hit:
            found[key] = hit
        else:
            missing.append(key)

    common_dir = None
    if found:
        parents = {str(Path(p).parent) for p in found.values()}
        if len(parents) == 1:
            common_dir = next(iter(parents))

    return {
        "searched_dirs": [str(d) for d in dirs],
        "found": found,
        "missing": missing,
        "all_present": len(missing) == 0,
        "recommended_model_dir": common_dir or str(dirs[0]),
    }


def download_file(urls: List[str], dst: Path, min_bytes: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_suffix(dst.suffix + ".part")
    last_err: Optional[Exception] = None

    for url in urls:
        print(f"[download] {dst.name} <- {url}", flush=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "agy-vocal-coach-installer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    if total > 0 and done % (32 * 1024 * 1024) < len(chunk):
                        pct = done * 100.0 / total
                        print(f"  ... {done / (1024**2):.1f} / {total / (1024**2):.1f} MiB ({pct:.1f}%)", flush=True)
            if not is_valid_file(part, min_bytes):
                raise IOError(f"下载文件大小异常: {part.stat().st_size} bytes < {min_bytes}")
            shutil.move(str(part), str(dst))
            print(f"[download] 完成: {dst}", flush=True)
            return
        except Exception as exc:
            last_err = exc
            print(f"[download] 源失败 ({exc})，尝试下一候选源...", flush=True)
            if part.exists():
                part.unlink(missing_ok=True)

    raise RuntimeError(f"无法下载模型文件 {dst.name}: {last_err}")


def install_skill(
    skills_dir: Path,
    python_exe: str,
    model_dir: Path,
    output_dir: Path,
    reference_dirs: List[str],
) -> Path:
    if not SKILL_SRC_DIR.is_dir():
        raise FileNotFoundError(f"未找到 skill 模板目录: {SKILL_SRC_DIR}")

    skills_dir.mkdir(parents=True, exist_ok=True)
    for rel in [
        Path("SKILL.md"),
        Path("references") / "handbook_template.md",
        Path("scripts") / "prep_vocal_analysis.py",
        Path("scripts") / "pitch_analyze.py",
    ]:
        src = SKILL_SRC_DIR / rel
        dst = skills_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    cfg = {
        "python_exe": python_exe,
        "model_dir": str(model_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "reference_dirs": [str(Path(d).expanduser().resolve()) for d in reference_dirs],
    }
    cfg_path = skills_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def verify_install(skills_dir: Path) -> int:
    print(f"=== Verifying vocal-coach installation at {skills_dir} ===")
    ok = True
    for rel in [
        "SKILL.md",
        "config.json",
        "references/handbook_template.md",
        "scripts/prep_vocal_analysis.py",
        "scripts/pitch_analyze.py",
    ]:
        p = skills_dir / rel
        if p.is_file():
            print(f"  [PASS] {rel}")
        else:
            print(f"  [FAIL] Missing {rel}")
            ok = False

    cfg_path = skills_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        py = cfg.get("python_exe") or detect_python_exe()
        deps = check_python_deps(py)
        ffmpeg = deps.get("ffmpeg")
        print(f"  [{'PASS' if ffmpeg else 'FAIL'}] ffmpeg: {ffmpeg or 'NOT FOUND'}")
        if not ffmpeg:
            ok = False

        pkgs = deps.get("packages") or {}
        for name in REQUIRED_PACKAGES:
            present = bool(pkgs.get(name))
            print(f"  [{'PASS' if present else 'FAIL'}] python package '{name}' ({py})")
            if not present:
                ok = False
        print(f"  [INFO] CUDA GPU available: {deps.get('cuda_available')}")

        mdir = cfg.get("model_dir")
        m_info = detect_models([mdir] if mdir else [])
        for key, spec in MODEL_SPECS.items():
            present = key in m_info["found"]
            status = "PASS" if present else "WARN"
            print(f"  [{status}] model {spec['filename']} -> {m_info['found'].get(key, 'NOT FOUND')}")
        if not m_info["all_present"]:
            print("  [HINT] 缺失模型可运行: python install.py --download-missing-models")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="agy-vocal-coach 智能安装与自检工具")
    parser.add_argument("--detect-models", action="store_true", help="检测本机是否已有 RoFormer 模型")
    parser.add_argument("--check-deps", action="store_true", help="检测 FFmpeg 与 Python 依赖状态")
    parser.add_argument("--download-missing-models", action="store_true", help="下载缺失的 RoFormer 模型与配置")
    parser.add_argument("--install", action="store_true", help="部署 vocal-coach Skill 与 config.json")
    parser.add_argument("--verify", action="store_true", help="校验已安装的 Skill、依赖与模型")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检测结果")
    parser.add_argument("--search-dir", action="append", default=[], help="附加模型搜索目录（可多次传入）")
    parser.add_argument("--model-dir", default=None, help="指定模型存放目录")
    parser.add_argument("--skills-dir", default=str(DEFAULT_SKILLS_DIR), help="Skill 安装目标目录")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="练唱手册默认输出目录")
    parser.add_argument("--reference-dir", action="append", default=[], help="可选：本地原唱/歌词参考曲库目录")
    parser.add_argument("--python-exe", default=None, help="显式指定运行脚本的 Python 可执行文件路径")
    args = parser.parse_args()

    skills_dir = Path(args.skills_dir).expanduser().resolve()
    python_exe = detect_python_exe(args.python_exe)

    if args.detect_models:
        search = ([args.model_dir] if args.model_dir else []) + args.search_dir
        res = detect_models(search)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"All models present: {res['all_present']}")
            print(f"Recommended model_dir: {res['recommended_model_dir']}")
            for k, p in res["found"].items():
                print(f"  [FOUND]   {k}: {p}")
            for k in res["missing"]:
                print(f"  [MISSING] {k}: {MODEL_SPECS[k]['filename']}")
        return 0

    if args.check_deps:
        res = check_python_deps(python_exe)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"Python: {res.get('python_exe')}")
            print(f"FFmpeg: {res.get('ffmpeg')}")
            print(f"CUDA:   {res.get('cuda_available')}")
            for k, v in (res.get("packages") or {}).items():
                print(f"  {'[OK]  ' if v else '[MISS]'} {k}")
        return 0

    if args.verify:
        return verify_install(skills_dir)

    # 默认若无单一子命令，则执行安装流程
    do_install = args.install or args.download_missing_models or (
        not args.detect_models and not args.check_deps and not args.verify
    )

    search = ([args.model_dir] if args.model_dir else []) + args.search_dir
    m_res = detect_models(search)
    model_dir = Path(args.model_dir).expanduser().resolve() if args.model_dir else Path(m_res["recommended_model_dir"])

    if args.download_missing_models:
        for key in m_res["missing"]:
            spec = MODEL_SPECS[key]
            dst = model_dir / str(spec["filename"])
            download_file(list(spec["urls"]), dst, int(spec["min_bytes"]))

    if do_install:
        out_dir = Path(args.output_dir).expanduser().resolve()
        cfg_path = install_skill(
            skills_dir=skills_dir,
            python_exe=python_exe,
            model_dir=model_dir,
            output_dir=out_dir,
            reference_dirs=args.reference_dir,
        )
        print(f"[install] vocal-coach Skill 已部署到: {skills_dir}")
        print(f"[install] 配置文件已写入: {cfg_path}")
        print("[install] 建议运行 `python install.py --verify` 进行自检。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
