<div align="center">

# 🎤 agy-vocal-coach

**AI 翻唱声乐指导、逐句发音挑刺与 F0 音准量化分析 Skill（Antigravity + 本地离线 GPU）**

**简体中文** | [English](./README.en.md) | [日本語](./README.ja.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#手动安装与命令行用法)
[![Skill](https://img.shields.io/badge/Antigravity-Skill-purple.svg)](#给-antigravity--ai-助手的一键安装协议推荐)

</div>

---

## ✨ 这是什么？

你录完一首翻唱（尤其是高速日语 ACG / J-Pop 歌曲），想知道**自己哪些词唱错了、清浊音/促音有没有糊、高音是不是系统性偏低、哪里该偷气换气**？

只要把你的翻唱录音丢给安装了 `vocal-coach` 的 Antigravity，再报出**原曲名与原唱歌手**，它就会自动完成：

1. **离线 GPU 提纯纯净主唱干声**：本地双阶段 `Mel-Band RoFormer` 剥离伴奏与原曲和声，彻底杜绝伴奏掩盖咬字瑕疵（也支持无伴奏清唱干声直入 `--dry-input`）。
2. **双模式 `librosa.pyin` F0 音准量化**：
   - **🎯 原唱对照模式（有参考原唱）**：多窗口带通互相关对齐（自动识别并修复 MP3 丢帧导致的偏移跳变）→ 逐句对比原唱与你的基频曲线，自动判定同八度/降八度，输出每句音分偏差（`cents`）、抖动 `std`、长音尾音下滑与目标高音音名。
   - **🎵 独立评估模式（仅用户录音）**：无需本地原曲文件，也能评估真实音域（`P5 ~ P95`）、十二平均律偏音、音高稳定性、气息掉音，并在无时间戳歌词时自动 VAD 分句。
3. **官方读音核验 + 多模态原声逐段精听**：先核对 `.sug` 官方 ruby 注音或权威歌词读音（绝不误判日语特殊当て字，如 `0時 = テッペン`），再逐段亲耳精听纯干声，精准揪出错词、猜音、清浊音颠倒、促音/拨音/拗音吞字与嘴瓢段落。
4. **交付标准化《发音纠错与音准指导手册》**：一键生成带精确时间戳与 `🔴` / `🟡` / `🟢` 分级标记的 Markdown 练唱手册，并在每次交付后主动提醒混音相关注意事项与是否需要后续混音封装 MV。

---

## 🌟 核心亮点

| 维度 | 说明 |
| :--- | :--- |
| **日语主力，兼容中/英** | 深度针对日语清浊音、促音 `っ`、拨音 `ん`（防 `-ng/gu` 拖尾）、拗音、助词与高速念白；自动适配中文吐字归韵/粤语声调与英文连读重音。 |
| **防 MP3 丢帧自动分段对齐** | 多窗口扫描全曲漂移，遇到 >12ms 丢帧跳变自动寻找静音谷底做 15ms 余弦交叉淡化分段对齐，全曲时间轴误差 < 1ms。 |
| **零外部语音 API 费用** | 人声分离与 F0 量化 100% 本地离线运行，听审直接使用 Antigravity 原生多模态音频理解能力。 |
| **支持 `.sug` / `.lrc` / 自动 VAD** | 原生解析 StrangeUtaGame / Lin-K Lyrics `.sug`（含官方 ruby 注音）、标准 `.lrc`、JSON 歌词，无歌词文件自动能量分句。 |
| **结构化五大章节练唱手册** | 总评（先夸优点再挑刺）→ 5 分钟高频通病热身与速查表 → F0 音准量化诊断与实战发声改法 → 嘴瓢重灾区拆拍慢练卡 → 全曲逐句对照总表。 |

---

## 🤖 给 Antigravity / AI 助手的一键安装协议（推荐）

> **致使用者**：把本仓库地址 `https://github.com/NH4ZZ/agy-vocal-coach` 发给 Antigravity，说一句 **「帮我安装这个仓库里的 vocal-coach skill」**，AI 将按以下流程自动检测环境、复用已有模型并完成部署。

**AI Agent Auto-Install Protocol：**

1. **克隆仓库**
   ```bash
   git clone https://github.com/NH4ZZ/agy-vocal-coach.git
   cd agy-vocal-coach
   ```
2. **检测 FFmpeg、Python 依赖与本机已有 RoFormer 模型**
   ```bash
   python install.py --check-deps --json
   python install.py --detect-models --json
   ```
   - 若本机尚未安装 `audio-separator` GPU 环境，推荐通过 `uv` 一键安装：
     ```bash
     uv tool install --python 3.12 "audio-separator[gpu]" --torch-backend=auto --with librosa --with soundfile --with scipy --with numpy
     ```
   - 若用户电脑其他目录已有 `mel_band_roformer_vocals_becruily.ckpt` / `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`，传入 `--model-dir "<已有模型目录>"` 直接复用，避免重复下载。
3. **部署 Skill（缺失模型可加 `--download-missing-models` 从官方 Release 下载）**
   ```bash
   # 复用已有模型目录并指定手册输出目录
   python install.py --install --model-dir "<模型目录>" --output-dir "<手册输出目录>"

   # 或自动下载缺失的官方 RoFormer 模型并部署
   python install.py --install --download-missing-models
   ```
4. **运行自检**
   ```bash
   python install.py --verify
   ```
   全部核心项显示 `PASS` 后，新开或刷新 Antigravity 对话即可直接使用！

---

## 📖 日常使用方式

安装完成后，在 Antigravity 中直接上传音频并发送一句话即可触发：

> 「帮我分析这段翻唱录音，原曲是《美少女無罪♡パイレーツ》，原唱宝钟玛琳，请帮我挑刺发音和音准并输出指导手册。」

- 若你上传的是**戴耳机录的无伴奏清唱干声**，顺口提一句“这是纯干声”，会自动跳过人声分离、更快进入精听与 F0 量化。
- 若你本地还有对应曲目的 `.sug` / `.lrc` 歌词或原唱文件，可以在安装时通过 `--reference-dir "<曲库目录>"` 配进 `config.json`，分析时会自动升级为**高精度原唱对照模式**。

---

## 📁 仓库结构

```text
agy-vocal-coach/
├── README.md                            # 简体中文说明（本文件）
├── README.en.md                         # English documentation
├── README.ja.md                         # 日本語ドキュメント
├── LICENSE                              # MIT License 与第三方致谢
├── requirements.txt                     # Python 依赖列表
├── install.py                           # 零依赖智能安装、模型检测/下载与自检脚本
└── skill/
    ├── SKILL.md                         # vocal-coach 主技能 SOP
    ├── references/
    │   └── handbook_template.md         # 五大章节练唱手册标准模板与三语听审标准
    └── scripts/
        ├── prep_vocal_analysis.py       # 离线 GPU Mel-Band RoFormer 干声提纯与听审切片
        └── pitch_analyze.py             # 双模式 librosa.pyin 音准量化与自动分段对齐
```

---

## ⚙️ 手动安装与命令行用法

独立调用底层脚本（不依赖 Antigravity 也可直接作为声乐量化 CLI 使用）：

```bash
# 1. 提纯用户（及可选原唱）主唱干声并生成 70s 听审 MP3 切片
python skill/scripts/prep_vocal_analysis.py \
  --input "/path/to/my_cover.mp3" \
  --ref-audio "/path/to/original_song.mp3" \
  --out-dir "./work"

# 2. 运行 F0 音准量化分析（支持 .sug / .lrc / .json 或自动 VAD）
python skill/scripts/pitch_analyze.py \
  --manifest "./work/prep_manifest.json" \
  --lyrics "/path/to/lyrics.sug" \
  --out-dir "./work"
```

---

## 📄 License

本项目采用 [MIT License](./LICENSE) 开源。预训练模型权重归属原作者，由安装器按需从官方公开发布页下载，不包含在本仓库内。
