#!/usr/bin/env python3
"""
vocal-coach 双模式声乐音准量化脚本：
- 模式 A（reference 对照模式）：提供原唱主唱干声（--ref-lead）时
  1. 自动进行多窗口带通互相关对齐（优先使用伴奏轨 user_inst vs orig_inst，无伴奏则用人声轨）
  2. 自动检测 MP3 坏帧/变速导致的偏移跳变（>12ms），在静音谷底做 15ms 余弦交叉淡化分段对齐
  3. 用 librosa.pyin 逐句对比 user_lead_aligned 与 orig_lead 的 F0 基频（自动检测 octave_shift 同八度/降八度）
  4. 输出逐句 cents_med / cents_std / tail_drop_cents / orig_high_note / user_rms_db 等精确指标
- 模式 B（standalone 独立模式）：无原唱参考时
  1. 用 librosa.pyin 提取用户整曲 F0 曲线，统计真实音域（P5~P95）与音级分布
  2. 逐句（支持 .sug / .lrc / .json 歌词时间戳，或自动 VAD 人声活性分句）评估相对十二平均律最近半音的偏音、音高抖动 std、长音收尾下滑与能量掉气情况

输出：<out-dir>/pitch_report.json，并打印重点问题摘要到标准输出。
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path


TARGET_SR = 44100


def configure_sandbox_env(work_dir: Path) -> None:
    cache_dir = work_dir / "numba_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(cache_dir)
    os.environ["TMP"] = str(cache_dir)
    os.environ["TEMP"] = str(cache_dir)


def load_audio_44k(path: Path):
    import numpy as np
    import soundfile as sf
    import librosa

    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != TARGET_SR:
        ch_list = [librosa.resample(x[:, c], orig_sr=sr, target_sr=TARGET_SR) for c in range(x.shape[1])]
        x = np.stack(ch_list, axis=1).astype(np.float32)
    mono = x.mean(axis=1)
    return mono, x


def parse_sug_lyrics(path: Path) -> list[dict]:
    """解析 StrangeUtaGame / Lin-K Lyrics (.sug) 项目文件，保留官方 ruby 注音与精确时间戳。"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    singer_map = {s.get("id"): s.get("name", "") for s in data.get("singers", [])}
    lines = []
    idx = 0
    for sent in data.get("sentences", []):
        chars = sent.get("characters", [])
        if not chars:
            continue
        text_parts = []
        read_parts = []
        ts_all = []
        end_ts_all = []
        for ch in chars:
            c = ch.get("char", "")
            text_parts.append(c)
            ruby = ch.get("ruby")
            if isinstance(ruby, dict) and ruby.get("parts"):
                read_parts.append("".join(p.get("text", "") for p in ruby["parts"]))
            else:
                read_parts.append(c)
            for t in ch.get("timestamps", []) or []:
                if isinstance(t, (int, float)):
                    ts_all.append(float(t) / 1000.0)
            et = ch.get("sentence_end_ts")
            if isinstance(et, (int, float)):
                end_ts_all.append(float(et) / 1000.0)

        text = "".join(text_parts).strip()
        reading = "".join(read_parts).strip()
        if not text or not ts_all:
            continue
        start_s = min(ts_all)
        end_s = max(end_ts_all) if end_ts_all else (max(ts_all) + 0.4)
        if end_s <= start_s:
            end_s = start_s + 0.5
        idx += 1
        lines.append({
            "idx": idx,
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "singer": singer_map.get(sent.get("singer_id"), ""),
            "text": text,
            "reading": reading,
        })
    return lines


def parse_lrc_lyrics(path: Path, total_dur_s: float) -> list[dict]:
    """解析标准 .lrc 歌词文件，支持多时间戳展开与自动推导句末时间。"""
    tag_re = re.compile(r"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")
    raw_items = []
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            matches = list(tag_re.finditer(line))
            if not matches:
                continue
            text = tag_re.sub("", line).strip()
            if not text:
                continue
            for m in matches:
                mm = int(m.group(1))
                ss = int(m.group(2))
                frac = m.group(3) or "0"
                ms = int(frac.ljust(3, "0")[:3])
                t_s = mm * 60.0 + ss + ms / 1000.0
                raw_items.append((t_s, text))

    raw_items.sort(key=lambda x: x[0])
    lines = []
    for i, (start_s, text) in enumerate(raw_items):
        if i + 1 < len(raw_items):
            end_s = min(raw_items[i + 1][0], start_s + 10.0)
        else:
            end_s = min(total_dur_s, start_s + 6.0)
        if end_s <= start_s + 0.2:
            end_s = start_s + 0.5
        lines.append({
            "idx": i + 1,
            "start_s": round(start_s, 3),
            "end_s": round(end_s, 3),
            "singer": "",
            "text": text,
            "reading": text,
        })
    return lines


def load_lyrics(lyrics_path: Path | None, total_dur_s: float) -> list[dict]:
    if lyrics_path is None:
        return []
    ext = lyrics_path.suffix.lower()
    if ext == ".sug":
        return parse_sug_lyrics(lyrics_path)
    if ext in (".lrc", ".irc"):
        return parse_lrc_lyrics(lyrics_path, total_dur_s)
    if ext == ".json":
        with open(lyrics_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "sentences" in data:
            return parse_sug_lyrics(lyrics_path)
        return data
    raise ValueError(f"暂不支持的歌词格式: {lyrics_path.suffix}")


def auto_vad_phrases(mono_22k, sr: int = 22050, hop: int = 256) -> list[dict]:
    """当没有时间戳歌词时，根据纯人声干声能量自动切分乐句段落。"""
    import numpy as np
    import librosa

    rms = librosa.feature.rms(y=mono_22k, frame_length=2048, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    peak_db = 20.0 * np.log10(max(float(np.percentile(rms, 95)), 1e-8))
    thresh_db = max(peak_db - 26.0, -48.0)
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    active = rms_db > thresh_db

    # 合并小于 0.45s 的短间隙
    min_gap_frames = int(0.45 * sr / hop)
    i = 0
    n = len(active)
    while i < n:
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            if i > 0 and j < n and (j - i) < min_gap_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    # 提取连续段并拆分过长段（>8s）
    phrases = []
    i = 0
    idx = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            s_t = float(times[i])
            e_t = float(times[min(j - 1, n - 1)])
            if e_t - s_t >= 0.45:
                cur = s_t
                while cur < e_t - 0.35:
                    nxt = min(e_t, cur + 6.0)
                    idx += 1
                    phrases.append({
                        "idx": idx,
                        "start_s": round(cur, 3),
                        "end_s": round(nxt, 3),
                        "singer": "",
                        "text": f"[乐句 #{idx:02d}]",
                        "reading": "",
                    })
                    cur = nxt
            i = j
        else:
            i += 1
    return phrases


def find_quiet_cut(audio_2d, approx_sec: float, sr: int = TARGET_SR, search_rad: float = 0.8) -> int:
    import numpy as np
    c = int(approx_sec * sr)
    r = int(search_rad * sr)
    s0 = max(0, c - r)
    s1 = min(len(audio_2d), c + r)
    if s1 <= s0:
        return max(0, min(len(audio_2d) - 1, c))
    win = max(1, int(0.04 * sr))
    mono = np.mean(np.abs(audio_2d[s0:s1]), axis=1)
    env = np.convolve(mono, np.ones(win) / win, mode="same")
    return s0 + int(np.argmin(env))


def scan_and_align_audio(
    ref_corr_mono,
    user_corr_mono,
    user_lead_2d,
    target_len: int,
    sr: int = TARGET_SR,
):
    """
    多窗口带通互相关扫描，若检测到跳帧/明显漂移（>12ms）则自动在静音谷底分段对齐。
    返回: (aligned_user_lead_2d, align_info_dict)
    """
    import numpy as np
    from scipy.signal import butter, fftconvolve, sosfiltfilt

    sos = butter(4, [120, 3800], btype="bandpass", fs=sr, output="sos")
    r_bp = sosfiltfilt(sos, ref_corr_mono)
    u_bp = sosfiltfilt(sos, user_corr_mono)

    # 1. 全局粗对齐（下采样 4x，搜索范围 ±15s）
    ds = 4
    r_ds = r_bp[::ds]
    u_ds = u_bp[::ds]
    max_lag_ds = int(15 * sr / ds)
    dur_u = len(user_corr_mono) / sr
    s0_sec = min(15.0, max(0.0, dur_u * 0.12))
    s1_sec = min(dur_u - 2.0, s0_sec + 110.0)
    s0 = int(s0_sec * sr / ds)
    s1 = max(s0 + int(5 * sr / ds), int(s1_sec * sr / ds))
    s1 = min(s1, len(u_ds))

    seg_u = u_ds[s0:s1]
    r_start = max(0, s0 - max_lag_ds)
    r_end = min(len(r_ds), s1 + max_lag_ds)
    seg_r = r_ds[r_start:r_end]

    if len(seg_r) >= len(seg_u) and len(seg_u) > 0:
        corr = fftconvolve(seg_r, seg_u[::-1], mode="valid")
        best_i = int(np.argmax(corr))
        coarse_offset = ((r_start + best_i) - s0) * ds
    else:
        coarse_offset = 0

    # 2. 多窗口精搜（每 25s 采样一个 20s 窗口）
    win_sec = 20.0
    step_sec = 25.0
    search_rad = int(0.6 * sr)
    win_records = []
    t_cur = 5.0
    while t_cur + win_sec <= dur_u - 2.0:
        us0 = int(t_cur * sr)
        us1 = us0 + int(win_sec * sr)
        rs0 = us0 + coarse_offset - search_rad
        rs1 = us1 + coarse_offset + search_rad
        if rs0 >= 0 and rs1 <= len(r_bp):
            c = fftconvolve(r_bp[rs0:rs1], u_bp[us0:us1][::-1], mode="valid")
            bi = int(np.argmax(c))
            if 0 < bi < len(c) - 1:
                y0, y1, y2 = c[bi - 1], c[bi], c[bi + 1]
                delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            else:
                delta = 0.0
            off = float((rs0 + bi + delta) - us0)
            denom = float(
                np.linalg.norm(r_bp[rs0 + bi : rs0 + bi + (us1 - us0)])
                * np.linalg.norm(u_bp[us0:us1])
                + 1e-12
            )
            norm_corr = float(c[bi] / denom)
            win_records.append({
                "t_center_s": round(t_cur + win_sec * 0.5, 2),
                "offset_smp": int(round(off)),
                "offset_s": round(off / sr, 5),
                "norm_corr": round(norm_corr, 4),
            })
        t_cur += step_sec

    reliable = [w for w in win_records if w["norm_corr"] >= 0.12]
    if not reliable:
        reliable = win_records

    if not reliable:
        global_off = int(coarse_offset)
        segs = [(0, len(user_lead_2d), global_off)]
        mode = "global_coarse"
        drift_ms = 0.0
    else:
        offs = [w["offset_smp"] for w in reliable]
        global_off = int(round(float(np.median(offs))))
        drift_ms = (max(offs) - min(offs)) / sr * 1000.0

        # 检查是否存在 >12ms 的持续性跳变（例如 MP3 丢帧）
        jump_indices = []
        for k in range(1, len(reliable)):
            if abs(reliable[k]["offset_smp"] - reliable[k - 1]["offset_smp"]) > int(0.012 * sr):
                jump_indices.append(k)

        if jump_indices:
            mode = "piecewise_auto"
            groups = []
            prev = 0
            for ji in jump_indices:
                groups.append(reliable[prev:ji])
                prev = ji
            groups.append(reliable[prev:])

            cuts = [0]
            for g_i in range(len(groups) - 1):
                mid_t = 0.5 * (groups[g_i][-1]["t_center_s"] + groups[g_i + 1][0]["t_center_s"])
                cut_smp = find_quiet_cut(user_lead_2d, mid_t, sr=sr, search_rad=2.5)
                cuts.append(max(cuts[-1] + sr, min(len(user_lead_2d) - sr, cut_smp)))
            cuts.append(len(user_lead_2d))

            segs = []
            for g_i, grp in enumerate(groups):
                g_off = int(round(float(np.median([w["offset_smp"] for w in grp]))))
                segs.append((cuts[g_i], cuts[g_i + 1], g_off))
        else:
            mode = "global_fine"
            segs = [(0, len(user_lead_2d), global_off)]

    # 应用对齐（分段时带 15ms 余弦交叉淡化）
    out = np.zeros((target_len, user_lead_2d.shape[1]), dtype=np.float32)
    xf = int(0.015 * sr)
    for idx, (s0, s1, off) in enumerate(segs):
        chunk = user_lead_2d[s0:s1].astype(np.float64, copy=True)
        w = np.ones(len(chunk), dtype=np.float64)
        if idx > 0 and len(chunk) > 2 * xf:
            w[:xf] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, xf))
        if idx < len(segs) - 1 and len(chunk) > 2 * xf:
            w[-xf:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, xf))
        chunk *= w[:, None]
        dst0 = s0 + off
        dst1 = dst0 + len(chunk)
        a0 = max(0, dst0)
        a1 = min(target_len, dst1)
        if a1 > a0:
            out[a0:a1] += chunk[a0 - dst0 : a1 - dst0].astype(np.float32)

    align_info = {
        "mode": mode,
        "global_offset_samples": global_off,
        "global_offset_sec": round(global_off / sr, 5),
        "max_drift_ms": round(drift_ms, 2),
        "windows": win_records,
        "segments": [
            {
                "u_start_s": round(a / sr, 3),
                "u_end_s": round(b / sr, 3),
                "offset_samples": o,
                "offset_s": round(o / sr, 5),
            }
            for a, b, o in segs
        ],
    }
    return out, align_info


def export_clips(wav_path: Path, clips_dir: Path, prefix: str, clip_sec: int = 70) -> list[dict]:
    import soundfile as sf
    clips_dir.mkdir(parents=True, exist_ok=True)
    dur = float(sf.info(str(wav_path)).duration)
    clips = []
    start = 0
    while start < dur - 0.5:
        end = min(int(math.ceil(dur)), start + clip_sec)
        out_mp3 = clips_dir / f"{prefix}_{start:03d}_{end:03d}.mp3"
        subprocess.run([
            "ffmpeg", "-y", "-v", "warning",
            "-ss", str(start), "-to", str(end),
            "-i", str(wav_path),
            "-c:a", "libmp3lame", "-b:a", "192k",
            str(out_mp3),
        ], check=True)
        clips.append({"path": str(out_mp3), "start_s": start, "end_s": end})
        start += clip_sec
    return clips


def analyze_reference_mode(
    u_mono,
    o_mono,
    lyrics: list[dict],
    sr: int = TARGET_SR,
) -> dict:
    import numpy as np
    import librosa

    n_min = min(len(u_mono), len(o_mono))
    u_22 = librosa.resample(u_mono[:n_min], orig_sr=sr, target_sr=22050)
    o_22 = librosa.resample(o_mono[:n_min], orig_sr=sr, target_sr=22050)

    hop = 256
    print("[pitch] 提取用户与原唱 F0 曲线（librosa.pyin @ 22050Hz）...", flush=True)
    f0_u, _, vp_u = librosa.pyin(u_22, fmin=75, fmax=1150, sr=22050, hop_length=hop, frame_length=2048)
    f0_o, _, vp_o = librosa.pyin(o_22, fmin=75, fmax=1200, sr=22050, hop_length=hop, frame_length=2048)
    times = librosa.frames_to_time(np.arange(len(f0_u)), sr=22050, hop_length=hop)

    if not lyrics:
        lyrics = auto_vad_phrases(o_22, sr=22050, hop=hop)

    u_valid_all = (~np.isnan(f0_u)) & (vp_u > 0.35)
    valid = u_valid_all & (~np.isnan(f0_o)) & (vp_o > 0.35)

    raw_semi = 12.0 * np.log2(f0_u[valid] / f0_o[valid]) if np.any(valid) else np.array([0.0])
    global_semi_med = float(np.median(raw_semi))
    octave_shift = float(round(global_semi_med / 12.0) * 12.0)

    user_range = {}
    if np.sum(u_valid_all) >= 10:
        user_range = {
            "low_note_p5": librosa.hz_to_note(float(np.percentile(f0_u[u_valid_all], 5))),
            "median_note": librosa.hz_to_note(float(np.median(f0_u[u_valid_all]))),
            "high_note_p95": librosa.hz_to_note(float(np.percentile(f0_u[u_valid_all], 95))),
        }

    rms_u = librosa.feature.rms(y=u_22, frame_length=2048, hop_length=hop)[0]
    rms_o = librosa.feature.rms(y=o_22, frame_length=2048, hop_length=hop)[0]

    lines_out = []
    for ln in lyrics:
        s_t, e_t = float(ln["start_s"]), float(ln["end_s"])
        if e_t <= s_t:
            e_t = s_t + 0.5
        mask = (times >= s_t) & (times <= e_t)
        if not np.any(mask):
            continue
        u_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(rms_u[mask] ** 2))), 1e-8))
        o_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(rms_o[mask] ** 2))), 1e-8))

        m_val = mask & valid
        cents_med = cents_mean = cents_std = cents_p10 = cents_p90 = tail_drop = None
        orig_hi = user_hi = None
        if np.sum(m_val) >= 5:
            diff_semi = 12.0 * np.log2(f0_u[m_val] / f0_o[m_val]) - octave_shift
            diff_folded = ((diff_semi + 6.0) % 12.0) - 6.0
            cents = diff_folded * 100.0
            cents_med = round(float(np.median(cents)), 1)
            cents_mean = round(float(np.mean(cents)), 1)
            cents_std = round(float(np.std(cents)), 1)
            cents_p10 = round(float(np.percentile(cents, 10)), 1)
            cents_p90 = round(float(np.percentile(cents, 90)), 1)
            if len(cents) >= 12:
                q = max(3, len(cents) // 4)
                tail_drop = round(float(np.median(cents[-q:]) - np.median(cents[:q])), 1)
            orig_hi = librosa.hz_to_note(float(np.percentile(f0_o[m_val], 90)))
            user_hi = librosa.hz_to_note(float(np.percentile(f0_u[m_val], 90)))

        lines_out.append({
            "idx": ln["idx"],
            "start_s": round(s_t, 3),
            "end_s": round(e_t, 3),
            "singer": ln.get("singer", ""),
            "text": ln["text"],
            "reading": ln.get("reading", ""),
            "user_rms_db": round(u_rms_db, 1),
            "orig_rms_db": round(o_rms_db, 1),
            "valid_frames": int(np.sum(m_val)),
            "cents_med": cents_med,
            "cents_mean": cents_mean,
            "cents_std": cents_std,
            "cents_p10": cents_p10,
            "cents_p90": cents_p90,
            "tail_drop_cents": tail_drop,
            "orig_high_note": orig_hi,
            "user_high_note": user_hi,
        })

    return {
        "mode": "reference",
        "octave_shift_st": octave_shift,
        "global_raw_semi_med": round(global_semi_med, 2),
        "global_shifted_cents_med": round((global_semi_med - octave_shift) * 100.0, 1),
        "valid_overlap_frames": int(np.sum(valid)),
        "user_vocal_range": user_range,
        "lines": lines_out,
    }


def analyze_standalone_mode(u_mono, lyrics: list[dict], sr: int = TARGET_SR) -> dict:
    """无原唱参考模式：基于十二平均律音高量化、音域统计、长音稳定性与气息衰减分析。"""
    import numpy as np
    import librosa

    u_22 = librosa.resample(u_mono, orig_sr=sr, target_sr=22050)
    hop = 256
    print("[pitch] 独立模式：提取用户干声 F0 曲线（librosa.pyin @ 22050Hz）...", flush=True)
    f0_u, _, vp_u = librosa.pyin(u_22, fmin=75, fmax=1150, sr=22050, hop_length=hop, frame_length=2048)
    times = librosa.frames_to_time(np.arange(len(f0_u)), sr=22050, hop_length=hop)

    if not lyrics:
        lyrics = auto_vad_phrases(u_22, sr=22050, hop=hop)

    valid = (~np.isnan(f0_u)) & (vp_u > 0.35)
    midi_all = librosa.hz_to_midi(f0_u[valid]) if np.any(valid) else np.array([])
    cents_to_semi_all = (midi_all - np.round(midi_all)) * 100.0 if len(midi_all) else np.array([0.0])

    pitch_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    pc_hist = {}
    if len(midi_all):
        pcs = np.round(midi_all).astype(int) % 12
        total = len(pcs)
        for p_i, name in enumerate(pitch_names):
            pc_hist[name] = round(float(np.sum(pcs == p_i) / total), 3)

    user_range = {}
    if len(midi_all) >= 10:
        user_range = {
            "low_note_p5": librosa.hz_to_note(float(np.percentile(f0_u[valid], 5))),
            "median_note": librosa.hz_to_note(float(np.median(f0_u[valid]))),
            "high_note_p95": librosa.hz_to_note(float(np.percentile(f0_u[valid], 95))),
        }

    rms_u = librosa.feature.rms(y=u_22, frame_length=2048, hop_length=hop)[0]

    lines_out = []
    for ln in lyrics:
        s_t, e_t = float(ln["start_s"]), float(ln["end_s"])
        if e_t <= s_t:
            e_t = s_t + 0.5
        mask = (times >= s_t) & (times <= e_t)
        if not np.any(mask):
            continue
        u_rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(rms_u[mask] ** 2))), 1e-8))
        m_val = mask & valid
        cents_med = abs_cents_mean = cents_std = tail_drop = None
        user_hi = user_lo = None
        if np.sum(m_val) >= 5:
            midi_seg = librosa.hz_to_midi(f0_u[m_val])
            c_err = (midi_seg - np.round(midi_seg)) * 100.0
            cents_med = round(float(np.median(c_err)), 1)
            abs_cents_mean = round(float(np.mean(np.abs(c_err))), 1)
            cents_std = round(float(np.std(c_err)), 1)
            if len(midi_seg) >= 12:
                q = max(3, len(midi_seg) // 4)
                # 乐句尾段相对前半段是否整体下垂（仅在尾段半音变化小、属于拖长音时更有参考价值）
                tail_midi = midi_seg[-q:]
                if float(np.std(tail_midi)) < 0.8:
                    tail_drop = round(float((tail_midi[-1] - tail_midi[0]) * 100.0), 1)
            user_hi = librosa.hz_to_note(float(np.percentile(f0_u[m_val], 90)))
            user_lo = librosa.hz_to_note(float(np.percentile(f0_u[m_val], 10)))

        lines_out.append({
            "idx": ln["idx"],
            "start_s": round(s_t, 3),
            "end_s": round(e_t, 3),
            "singer": ln.get("singer", ""),
            "text": ln["text"],
            "reading": ln.get("reading", ""),
            "user_rms_db": round(u_rms_db, 1),
            "valid_frames": int(np.sum(m_val)),
            "nearest_semi_cents_med": cents_med,
            "abs_cents_mean": abs_cents_mean,
            "cents_std": cents_std,
            "tail_drift_cents": tail_drop,
            "user_high_note": user_hi,
            "user_low_note": user_lo,
        })

    return {
        "mode": "standalone",
        "global_nearest_semi_cents_med": round(float(np.median(cents_to_semi_all)), 1),
        "global_abs_cents_mean": round(float(np.mean(np.abs(cents_to_semi_all))), 1),
        "valid_voiced_frames": int(np.sum(valid)),
        "user_vocal_range": user_range,
        "pitch_class_distribution": pc_hist,
        "lines": lines_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="vocal-coach 双模式音准与时间轴量化分析脚本")
    parser.add_argument("--manifest", default=None, help="prep_vocal_analysis.py 生成的 prep_manifest.json 路径")
    parser.add_argument("--user-lead", default=None, help="用户纯主唱干声路径（若未传 --manifest 则必填）")
    parser.add_argument("--ref-lead", default=None, help="可选：原唱纯主唱干声路径（提供则启用高精度对照模式）")
    parser.add_argument("--user-inst", default=None, help="可选：用户录音剥离出的伴奏轨（用于更高精度对齐）")
    parser.add_argument("--ref-inst", default=None, help="可选：原唱剥离出的伴奏轨（用于更高精度对齐）")
    parser.add_argument("--lyrics", default=None, help="可选：歌词文件路径（支持 .sug / .lrc / .json）")
    parser.add_argument("--out-dir", required=True, help="输出目录")
    parser.add_argument("--clip-sec", type=int, default=70, help="对齐后重新切分的听审 MP3 长度（秒），默认 70")
    parser.add_argument("--skip-aligned-clips", action="store_true", help="对照模式下不重复导出对齐版听审 MP3")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_sandbox_env(out_dir)

    user_lead_p = Path(args.user_lead).resolve() if args.user_lead else None
    ref_lead_p = Path(args.ref_lead).resolve() if args.ref_lead else None
    user_inst_p = Path(args.user_inst).resolve() if args.user_inst else None
    ref_inst_p = Path(args.ref_inst).resolve() if args.ref_inst else None

    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as f:
            man = json.load(f)
        stems = man.get("stems", {})
        if user_lead_p is None and stems.get("user_lead"):
            user_lead_p = Path(stems["user_lead"])
        if ref_lead_p is None and stems.get("orig_lead"):
            ref_lead_p = Path(stems["orig_lead"])
        if user_inst_p is None and stems.get("user_inst"):
            user_inst_p = Path(stems["user_inst"])
        if ref_inst_p is None and stems.get("orig_inst"):
            ref_inst_p = Path(stems["orig_inst"])

    if user_lead_p is None or not user_lead_p.exists():
        print("[ERROR] 必须提供有效的 --user-lead 或包含 user_lead 的 --manifest", file=sys.stderr)
        return 1

    import soundfile as sf

    u_mono, u_2d = load_audio_44k(user_lead_p)
    u_dur = len(u_mono) / TARGET_SR

    lyrics_p = Path(args.lyrics).resolve() if args.lyrics else None
    if lyrics_p is not None and not lyrics_p.exists():
        print(f"[ERROR] 找不到歌词文件: {lyrics_p}", file=sys.stderr)
        return 1

    if ref_lead_p is not None and ref_lead_p.exists():
        print("[pitch] 检测到原唱主唱干声 -> 启用【高精度原唱对照模式】", flush=True)
        o_mono, o_2d = load_audio_44k(ref_lead_p)
        o_dur = len(o_mono) / TARGET_SR
        lyrics = load_lyrics(lyrics_p, o_dur)

        # 优先用伴奏轨互相关对齐（抗跑调/抢拍干扰），否则用人声轨对齐
        if user_inst_p and user_inst_p.exists() and ref_inst_p and ref_inst_p.exists():
            print("[pitch] 使用伴奏轨 (user_inst vs orig_inst) 进行高精度互相关对齐...", flush=True)
            u_corr, _ = load_audio_44k(user_inst_p)
            r_corr, _ = load_audio_44k(ref_inst_p)
        else:
            print("[pitch] 使用人声干声 (user_lead vs orig_lead) 进行互相关对齐...", flush=True)
            u_corr, r_corr = u_mono, o_mono

        aligned_2d, align_info = scan_and_align_audio(
            ref_corr_mono=r_corr,
            user_corr_mono=u_corr,
            user_lead_2d=u_2d,
            target_len=len(o_2d),
            sr=TARGET_SR,
        )
        aligned_wav = out_dir / "user_lead_aligned.wav"
        sf.write(str(aligned_wav), aligned_2d, TARGET_SR, subtype="PCM_24")
        print(
            f"[pitch] 对齐完成: mode={align_info['mode']}, "
            f"offset={align_info['global_offset_sec']:+.4f}s, "
            f"max_drift={align_info['max_drift_ms']:.2f}ms",
            flush=True,
        )

        aligned_clips = []
        if not args.skip_aligned_clips:
            aligned_clips = export_clips(aligned_wav, out_dir / "aligned_clips", "lead_aligned", args.clip_sec)

        report = analyze_reference_mode(aligned_2d.mean(axis=1), o_mono, lyrics, sr=TARGET_SR)
        report["alignment"] = align_info
        report["user_lead_aligned"] = str(aligned_wav)
        report["aligned_clips"] = aligned_clips
    else:
        print("[pitch] 未提供原唱参考 -> 启用【独立 F0 量化评估模式】", flush=True)
        lyrics = load_lyrics(lyrics_p, u_dur)
        report = analyze_standalone_mode(u_mono, lyrics, sr=TARGET_SR)

    report["lyrics_source"] = str(lyrics_p) if lyrics_p else "auto_vad"
    out_json = out_dir / "pitch_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n[pitch] 报告已写入: {out_json}", flush=True)
    print(f"[pitch] 用户音域估计: {report.get('user_vocal_range')}", flush=True)

    if report["mode"] == "reference":
        print(
            f"[pitch] 八度关系: octave_shift={report['octave_shift_st']:+.0f} st, "
            f"全局偏音中位数={report['global_shifted_cents_med']:+.1f} cents",
            flush=True,
        )
        print("\n=== 重点关注乐句（|cents_med| >= 30 或 std >= 50 或 tail_drop <= -60）===", flush=True)
        for r in report["lines"]:
            cm = r["cents_med"]
            cs = r["cents_std"] or 0
            td = r["tail_drop_cents"] or 0
            if cm is not None and (abs(cm) >= 30 or cs >= 50 or td <= -60):
                print(
                    f"#{r['idx']:03d} [{r['start_s']:6.2f}-{r['end_s']:6.2f}] "
                    f"med={cm:+6.1f}c std={cs:5.1f}c drop={str(r['tail_drop_cents']):>6s} "
                    f"hi={str(r['orig_high_note']):>4s} rms={r['user_rms_db']:5.1f}dB | {r['text']}",
                    flush=True,
                )
    else:
        print(
            f"[pitch] 全局相对最近半音偏差中位数={report['global_nearest_semi_cents_med']:+.1f} cents, "
            f"绝对偏差均值={report['global_abs_cents_mean']:.1f} cents",
            flush=True,
        )
        print("\n=== 重点关注乐句（|nearest_semi| >= 22 或 abs_mean >= 30 或 std >= 28）===", flush=True)
        for r in report["lines"]:
            cm = r["nearest_semi_cents_med"]
            am = r["abs_cents_mean"] or 0
            cs = r["cents_std"] or 0
            if cm is not None and (abs(cm) >= 22 or am >= 30 or cs >= 28):
                print(
                    f"#{r['idx']:03d} [{r['start_s']:6.2f}-{r['end_s']:6.2f}] "
                    f"semi={cm:+5.1f}c abs={am:4.1f}c std={cs:4.1f}c "
                    f"hi={str(r['user_high_note']):>4s} rms={r['user_rms_db']:5.1f}dB | {r['text']}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
