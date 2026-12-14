<div align="center">

# 🎤 agy-vocal-coach

**AI Vocal Coaching, Line-by-Line Pronunciation Audit & F0 Pitch Quantification Skill for Antigravity (Offline GPU + Multimodal Listening)**

[简体中文](./README.md) | **English** | [日本語](./README.ja.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#manual-cli-usage)
[![Skill](https://img.shields.io/badge/Antigravity-Skill-purple.svg)](#ai-agent-one-click-install-protocol-recommended)

</div>

---

## ✨ What Is This?

Recorded a vocal cover (especially fast-paced Japanese ACG / J-Pop, Chinese, or English songs) and want an honest, actionable breakdown of **mispronounced lyrics, muffled consonants, systematic pitch drops, and where to take breaths**?

Just drop your recording into Antigravity with `vocal-coach` installed and tell it the **song title and original artist**. It automatically executes a full vocal coaching pipeline:

1. **Offline GPU Lead-Vocal Isolation**: Runs a 2-stage local `Mel-Band RoFormer` pipeline (`vocals_becruily` + `karaoke_aufr33_viperx`) to strip away backing instrumentals and harmonies, leaving an ultra-clean dry lead vocal (or pass `--dry-input` for acapella recordings).
2. **Dual-Mode `librosa.pyin` F0 Pitch Analysis**:
   - **🎯 Reference Comparison Mode** (when an original vocal reference is available): Multi-window bandpass cross-correlation alignment with automatic >12 ms MP3 frame-drop detection & quiet-valley cosine-crossfade piecewise alignment, followed by line-by-line F0 delta stats (`cents_med`, `cents_std`, tail pitch drop, octave-shift detection, target high notes).
   - **🎵 Standalone Mode** (cover audio only): Works without any local reference track—estimates real vocal range (`P5–P95`), equal-temperament semitone deviation, pitch stability, breath decay, and falls back to automatic VAD phrase segmentation when timed lyrics aren't provided.
3. **Official Reading Verification + Direct Multimodal Dry-Vocal Listening**: Verifies official kanji readings / ateji (e.g. `0時 = テッペン`) from `.sug` ruby annotations or authoritative lyric sources before auditing every dry-vocal clip by ear—never guessing from text alone.
4. **Standardized Vocal Coaching Handbook**: Delivers a structured Markdown handbook with exact timestamps, `🔴`/`🟡`/`🟢` severity tags, vocal technique drills, syllable-split practice cards, and a line-by-line audit table—plus a built-in post-delivery mixing reminder asking whether you'd like to proceed with mixing & MV muxing.

---

## 🌟 Key Features

| Feature | Details |
| :--- | :--- |
| **Japanese-First, Multilingual Ready** | Deep checks for Japanese voiced/unvoiced pairs (`清濁音`), geminate stops (`っ`), moraic nasal (`ん`), yōon (`拗音`), particles, and rapid spoken lines; seamlessly adapts to Chinese diction/tones and English vowels/linking/stress. |
| **Auto Frame-Drop Drift Repair** | Multi-window correlation detects dropped MP3 frames (>12 ms jumps) and automatically splices at quiet energy valleys with 15 ms cosine crossfades (<1 ms residual drift). |
| **Zero External Audio API Cost** | Stem isolation and F0 extraction run 100% locally offline; dry-vocal listening uses Antigravity's native multimodal audio understanding. |
| **`.sug` / `.lrc` / JSON / Auto-VAD** | Native parser for StrangeUtaGame / Lin-K Lyrics `.sug` files (preserving official ruby readings), standard `.lrc`, JSON lyrics, or automatic voice-activity phrase slicing. |
| **5-Section Actionable Handbook** | Executive summary → 5-minute high-frequency warm-up & lookup table → Quantitative F0 pitch diagnosis & vocal fixes → Tongue-twister slow-practice cards → Full song timestamped `🔴`/`🟡`/`🟢` table. |

---

## 🤖 AI Agent One-Click Install Protocol (Recommended)

> **For Users**: Share `https://github.com/NH4ZZ/agy-vocal-coach` with Antigravity and say **"Install the vocal-coach skill from this repository"**.

1. **Clone the repository**
   ```bash
   git clone https://github.com/NH4ZZ/agy-vocal-coach.git
   cd agy-vocal-coach
   ```
2. **Check FFmpeg, Python dependencies & existing RoFormer models**
   ```bash
   python install.py --check-deps --json
   python install.py --detect-models --json
   ```
   - To install a GPU-accelerated `audio-separator` Python environment via `uv`:
     ```bash
     uv tool install --python 3.12 "audio-separator[gpu]" --torch-backend=auto --with librosa --with soundfile --with scipy --with numpy
     ```
3. **Deploy the skill (reuse existing models or download missing ones from official releases)**
   ```bash
   # Reuse an existing model directory
   python install.py --install --model-dir "/path/to/models" --output-dir "/path/to/handbooks"

   # Or download missing official RoFormer weights and install
   python install.py --install --download-missing-models
   ```
4. **Verify installation**
   ```bash
   python install.py --verify
   ```

---

## 📖 Usage

Once installed, simply attach your vocal recording in Antigravity and ask:

> "Analyze my vocal cover of *Bishoujo Muzai♡Pirates* by Houshou Marine. Point out lyric/pronunciation mistakes and pitch issues, and generate a coaching handbook."

- Recorded dry acapella with headphones? Mention it's a dry vocal so the skill skips stem separation (`--dry-input`).
- Have a local library of `.sug`/`.lrc` lyrics or reference tracks? Register it with `--reference-dir` during installation to unlock automatic reference-aligned F0 comparison.

---

## 📁 Repository Structure

```text
agy-vocal-coach/
├── README.md                            # Simplified Chinese documentation
├── README.en.md                         # English documentation (this file)
├── README.ja.md                         # Japanese documentation
├── LICENSE                              # MIT License & third-party credits
├── requirements.txt                     # Python dependencies
├── install.py                           # Zero-dependency smart installer & verifier
└── skill/
    ├── SKILL.md                         # vocal-coach skill workflow SOP
    ├── references/
    │   └── handbook_template.md         # 5-section handbook template & multilingual rubric
    └── scripts/
        ├── prep_vocal_analysis.py       # Offline GPU Mel-Band RoFormer isolation & clip slicing
        └── pitch_analyze.py             # Dual-mode librosa.pyin F0 analysis & piecewise alignment
```

---

## ⚙️ Manual CLI Usage

You can also run the standalone Python scripts directly outside Antigravity:

```bash
# 1. Isolate dry lead vocals and slice 70s MP3 listening clips
python skill/scripts/prep_vocal_analysis.py \
  --input "/path/to/my_cover.mp3" \
  --ref-audio "/path/to/original_song.mp3" \
  --out-dir "./work"

# 2. Run dual-mode F0 pitch analysis (.sug / .lrc / .json or auto-VAD)
python skill/scripts/pitch_analyze.py \
  --manifest "./work/prep_manifest.json" \
  --lyrics "/path/to/lyrics.sug" \
  --out-dir "./work"
```

---

## 📄 License

Released under the [MIT License](./LICENSE). Pretrained Mel-Band RoFormer model weights remain the property of their respective authors and are fetched on demand from official public releases rather than bundled in this repository.
