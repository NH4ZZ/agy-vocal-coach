---
name: vocal-coach
description: >-
  AI vocal coaching, lyric pronunciation audit, and F0 pitch quantification skill (Japanese-first, also supports Chinese and English songs).
  Activate when the user shares a cover/vocal recording along with the original song title and artist, asking for pronunciation feedback, lyric accuracy checks, pitch/breath coaching, or a structured Vocal Coaching Handbook.
  Uses offline GPU Mel-Band RoFormer stem isolation + dual-mode librosa.pyin F0 analysis + multimodal dry-vocal listening to generate a standardized Markdown coaching handbook.
  Focuses purely on vocal coaching (never mixes audio automatically), and always reminds the user about mixing considerations and asks whether they want mixing + MV muxing after delivering the handbook.
---

# Vocal Coach — 发音纠错与音准量化指导工作流（`vocal-coach`）

## 配置与环境约定

技能安装目录（通常为 `~/.gemini/config/skills/vocal-coach/`）包含由 `install.py` 生成的 `config.json`（若不存在则按以下默认值回退）：
- `python_exe`：运行分离与分析的 Python 路径（优先 `audio-separator` GPU 环境，默认 `python`）
- `model_dir`：本地缓存的 RoFormer 模型目录（默认 `~/.vocal-coach/models`，也可通过 `VOCAL_COACH_MODEL_DIR` 覆盖）
- `output_dir`：指导手册默认输出目录（默认 `~/VocalCoach`，可自定义）
- `reference_dirs`：可选的本地参考曲库目录列表（用于自动查找同名 `.sug` / `.lrc` 歌词或原唱 `on_vocal` 音视频；为空时跳过）

> 执行前先读取同目录下的 `config.json`（若存在），将脚本路径、Python 可执行文件、模型目录与输出目录代入下方命令。

---

## 核心原则

1. **必须亲耳听纯干声，严禁盲猜或只靠文本推测**：先用本地 GPU 模型剥离伴奏与和声得到纯净主唱干声并切片，再用 `read_file` 逐段原声精听全部切片，结合 `librosa.pyin` 的真实 F0 实测数据下结论。
2. **先核官方读音再挑刺**：日语歌曲存在大量特殊当て字（如 `0時=テッペン`、`本気=マジ`、`宇宙=そら`）。挑刺前必须以官方 `.sug` ruby 注音或权威歌词读音为准，绝不误判官方读法。
3. **专注声乐指导，绝不覆盖原文件**：手册统一输出至 `<output_dir>/<曲名>_发音纠错与音准指导手册.md`（若同名已存在，追加日期或版本后缀），绝不改动用户原录音及外部素材。
4. **每次交付必须附带混音提醒与询问**：见第 6 步，不可遗漏。

---

## 执行步骤

### 第 1 步：确认输入信息并自动寻找参考素材

1. 从用户消息中获取：
   - **用户翻唱音频路径**（若用户直接上传文件，使用附件绝对路径）；
   - **原曲名**与**原唱歌手信息**；
   - **语种**（默认按曲名/歌手自动判定，日语为主，自动兼容中文/英文）；
   - 判断用户录音是**带伴奏翻唱**（默认）还是**纯净无伴奏清唱干声**（清唱时传 `--dry-input`）。
2. **优先查找本地高精度参考库（可选，无配置则跳过）**：
   - 检查用户是否主动提供了 `.sug` / `.lrc` 歌词或原唱音视频；
   - 若 `config.json` 的 `reference_dirs` 非空，可按曲名检索其中是否存在同名 `.sug` / `.lrc` 歌词及原唱 `on_vocal.*` 文件；找不到立即跳过，绝不卡死。
3. **联网核验官方歌词与读音**：
   - 若本地没有带官方注音的 `.sug` 歌词，使用联网搜索检索 `<原曲名> <歌手> 歌词 / lyrics / 読み方 / ふりがな`（以及歌曲原调 Key 与 BPM），确认完整准确歌词与所有特殊读音（当て字）。

---

### 第 2 步：运行干声提纯与听审切片脚本

运行 [prep_vocal_analysis.py](./scripts/prep_vocal_analysis.py)（内置离线 GPU FP16 RoFormer 双阶段模型读取、`NUMBA_CACHE_DIR` 沙盒防卡死补丁与同进程复用）：

```bash
# 1. 有原唱参考音视频时（推荐，一步同进程提纯用户主唱 + 原唱主唱）
"<python_exe>" "<skill_dir>/scripts/prep_vocal_analysis.py" \
  --input "<用户录音绝对路径>" \
  --ref-audio "<原唱音视频路径>" \
  --out-dir "<会话临时工作目录>"

# 2. 仅用户录音（无原唱参考文件）时
"<python_exe>" "<skill_dir>/scripts/prep_vocal_analysis.py" \
  --input "<用户录音绝对路径>" \
  --out-dir "<会话临时工作目录>"

# 3. 若用户提供的是无伴奏清唱干声，加 --dry-input
"<python_exe>" "<skill_dir>/scripts/prep_vocal_analysis.py" \
  --input "<用户清唱绝对路径>" \
  --dry-input \
  --out-dir "<会话临时工作目录>"
```

**验证点**：检查 `<work>/prep_manifest.json` 已生成，且 `<work>/clips/lead_*.mp3` 切片列表非空。

---

### 第 3 步：运行双模式 F0 音准量化脚本

运行 [pitch_analyze.py](./scripts/pitch_analyze.py)，脚本自动根据是否存在原唱主唱切换模式：
- **有原唱对照模式（`reference`）**：多窗口带通互相关对齐（自动检测 >12ms MP3 丢帧漂移并在静音谷底做 15ms 余弦交叉淡化分段对齐）→ 逐句对比 `user_lead_aligned` 与 `orig_lead` 的 F0 曲线，输出八度偏移 `octave_shift_st`、每句 `cents_med`、`cents_std`、`tail_drop_cents`、`orig_high_note` 及对齐版听审切片 `aligned_clips/lead_aligned_*.mp3`。
- **无原唱独立模式（`standalone`）**：直接对用户干声做 `librosa.pyin` 量化，统计真实音域（`P5 ~ P95`）、音级分布、相对十二平均律的偏音中位数、抖动 `std`、尾音下滑及能量掉气情况；若无时间戳歌词，自动按人声活性（VAD）分句。

```bash
# 带歌词文件（支持 .sug / .lrc / .json）
"<python_exe>" "<skill_dir>/scripts/pitch_analyze.py" \
  --manifest "<work>/prep_manifest.json" \
  --lyrics "<歌词文件路径>" \
  --out-dir "<work>"

# 无本地时间戳歌词文件（自动 VAD 分句）
"<python_exe>" "<skill_dir>/scripts/pitch_analyze.py" \
  --manifest "<work>/prep_manifest.json" \
  --out-dir "<work>"
```

**验证点**：检查 `<work>/pitch_report.json` 已生成，读取其重点摘要与逐句 F0 数据。

---

### 第 4 步：多模态原声逐段精听挑刺

1. **必须逐段调用 `read_file` 亲耳听完所有干声切片**（对照模式优先听 `aligned_clips/lead_aligned_*.mp3`，与原唱时间轴 100% 同步；独立模式听 `clips/lead_*.mp3`）。
2. 如遇到伴奏抢拍或念白和声不确定之处，再针对性回听原始录音对应时间段。
3. 结合 `pitch_report.json` 与亲耳听辨，对照 [handbook_template.md](./references/handbook_template.md) 中的**多语种听审重点**记录每一句真实问题：
   - **错词 / 猜音 / 漏字**：精准还原用户实际唱出的音，不笼统泛谈；
   - **清浊音 / 促音 / 拨音 / 元音口型**：归纳高频通病并给出一句话可执行的口腔/舌位改法；
   - **音准与气息**：只引用 `pitch_report.json` 真实数值，定位声乐发声根因并标出精确到秒的建议换气点；
   - **正向亮点**：挑选唱得稳、戏感好或爆发力强的句子标为 `🟢`。

---

### 第 5 步：撰写并交付标准化指导手册

1. 读取 [handbook_template.md](./references/handbook_template.md)，严格按五大章节骨架生成：
   `<output_dir>/<曲名>_发音纠错与音准指导手册.md`
2. 确认所有时间戳与音频对齐、统计数据与 `pitch_report.json` 一致、文件引用提供可点击的 `file:///` Markdown 链接。

---

### 第 6 步：向用户汇报并必做“混音与 MV 封装”提醒

汇报时包含：
1. 新生成手册的可点击文件链接、本次分析模式（原唱 F0 对照 / 无原唱独立评估）与 3~5 行核心提分摘要（优点 + Top 痛点）。
2. **【必做收尾提醒】每次交付结束前，必须主动提醒用户混音相关注意事项，并明确询问是否需要混音与封装 MV**：
   - 结合本次录音的客观条件给出混音提醒（例如：若本次输入含伴奏，提醒“AI 二次分离干声做混音会有高频损耗与轻微毛刺，如果之后想出高完成度正式翻唱混音，建议戴耳机录一版**纯净无伴奏清唱干声**”；若本次已是清唱干声，说明底子很适合直接做精细后期）；
   - 明确询问用户：**“这次是否需要我顺便帮你做混音并封装成 MV？（如需封装，顺手把背景视频路径告诉我即可）”**
   - 在用户明确答复前，**不自动启动混音或 MV 封装**。

---

## 故障排查

- **缺少本地 RoFormer 模型**：运行仓库根目录的 `python install.py --detect-models` 或 `python install.py --download-missing-models` 补齐 `mel_band_roformer_vocals_becruily.ckpt`、`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` 及其对应 `.yaml`。
- **找不到 GPU / 运行偏慢**：确保使用带 CUDA PyTorch 的 `audio-separator[gpu]` Python 环境；无独显时会自动降级至 CPU 运行。
