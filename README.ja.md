<div align="center">

# 🎤 agy-vocal-coach

**AI 歌ってみた発音チェック・F0 ピッチ定量分析・ボイトレ指導ハンドブック生成 Skill（Antigravity + オフライン GPU）**

[简体中文](./README.md) | [English](./README.en.md) | **日本語**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)](#手動インストールと-cli-使用例)
[![Skill](https://img.shields.io/badge/Antigravity-Skill-purple.svg)](#antigravity--ai-エージェント向け自動インストール手順推奨)

</div>

---

## ✨ 概要

「歌ってみた」の録音（特にテンポの速いアニソン・J-Pop・ボカロ曲など）を客観的にチェックして、**歌詞の間違い・滑舌の崩れ・音程の系統的なフラット／シャープ・ブレス位置**を具体的に知りたいときに使える Antigravity 用ボイトレ Skill です。

録音ファイルと**原曲名・アーティスト名**を伝えるだけで、以下の工程を自動実行します：

1. **オフライン GPU によるメインボーカル純化**：ローカル 2 段階 `Mel-Band RoFormer`（`vocals_becruily` + `karaoke_aufr33_viperx`）で伴奏と原曲コーラスを分離し、極めてクリアなドライボーカルを抽出（アカペラ録音は `--dry-input` で分離をスキップ可能）。
2. **デュアルモード `librosa.pyin` F0 ピッチ定量分析**：
   - **🎯 原曲比較モード（リファレンス音源あり）**：マルチウィンドウ相互相関による精密アライメント（MP3 フレーム落ちによる >12ms のズレを自動検出し、無音谷間で 15ms コサインクロスフェード分割補正）を実行後、フレーズごとに原曲 F0 との差分（`cents`）・ピッチ揺らぎ `std`・語尾のピッチ落ち・オクターブ差を数値化。
   - **🎵 スタンドアロンモード（録音ファイルのみ）**：原曲ファイルが手元になくても、実測音域（`P5–P95`）・平均律からのズレ・ロングトーンの安定性・声量減衰を分析し、タイムスタンプ歌詞が無い場合は VAD で自動フレーズ分割。
3. **公式読み方検証 ＋ マルチモーダル直接試聴**：`.sug` の公式ルビや信頼できる歌詞ソースで当て字（例：`0時 = テッペン`）を事前確認したうえで、分割したドライボーカルを全区間直接聴き込み、誤読・清濁音ミス・促音/撥音/拗音の飲み込み・早口セリフの噛みをピンポイントに指摘。
4. **標準化『発音矯正＆音程指導ハンドブック』を出力**：正確なタイムスタンプと `🔴` / `🟡` / `🟢` 評価付きの Markdown 練習帳を生成し、毎回納品時に MIX 向けの注意点確認と「MIX・MV 化が必要かどうか」を案内します。

---

## 🌟 主な特長

| 項目 | 内容 |
| :--- | :--- |
| **日本語特化 ＋ 中/英対応** | 日本語特有の清濁音（`か/が` 等）、促音 `っ` のタメ、撥音 `ん`（`-ng/gu` 化防止）、拗音、助詞、早口セリフを重点チェック。中国語・英語曲にも自動適応。 |
| **MP3 ズレ自動分割補正** | 曲全体でオフセットの揺れをスキャンし、フレーム落ちによる飛びを自動補正して全曲 <1ms の同期精度を確保。 |
| **外部音声 API 課金ゼロ** | ボーカル分離と F0 抽出は完全ローカル実行、試聴審査は Antigravity 標準のマルチモーダル音声理解を利用。 |
| **`.sug` / `.lrc` / JSON / 自動 VAD** | StrangeUtaGame / Lin-K Lyrics の `.sug`（公式ルビ保持）・標準 `.lrc`・JSON に対応。歌詞ファイル無しでも自動分節可能。 |
| **5 章構成の実践ハンドブック** | 総評（長所と優先課題）→ 5 分ウォームアップ＆清濁音早見表 → F0 定量診断と発声・ブレス改善法 → 噛みやすい箇所の区切り練習カード → 全曲タイムスタンプ別 `🔴`/`🟡`/`🟢` 一覧表。 |

---

## 🤖 Antigravity / AI エージェント向け自動インストール手順（推奨）

> **使い方**：Antigravity に `https://github.com/NH4ZZ/agy-vocal-coach` を渡して **「このリポジトリの vocal-coach skill をインストールして」** と伝えるだけで自動セットアップできます。

1. **リポジトリをクローン**
   ```bash
   git clone https://github.com/NH4ZZ/agy-vocal-coach.git
   cd agy-vocal-coach
   ```
2. **FFmpeg・Python 依存関係・既存 RoFormer モデルの検出**
   ```bash
   python install.py --check-deps --json
   python install.py --detect-models --json
   ```
   - GPU 対応の `audio-separator` 環境が無い場合は `uv` での導入を推奨：
     ```bash
     uv tool install --python 3.12 "audio-separator[gpu]" --torch-backend=auto --with librosa --with soundfile --with scipy --with numpy
     ```
3. **Skill の配備（既存モデル再利用、または公式リリースから不足分のみ取得）**
   ```bash
   # 既存モデルフォルダを再利用する場合
   python install.py --install --model-dir "<モデルフォルダ>" --output-dir "<出力フォルダ>"

   # 不足モデルを公式リリースから自動ダウンロードして配備する場合
   python install.py --install --download-missing-models
   ```
4. **動作検証**
   ```bash
   python install.py --verify
   ```

---

## 📖 日常の使い方

インストール後、Antigravity に録音ファイルを添付して以下のように依頼するだけです：

> 「この歌ってみた録音を分析して。原曲は宝鐘マリンの『美少女無罪♡パイレーツ』。発音ミスと音程のアドバイスをまとめたハンドブックを作って。」

- ヘッドホンで録音した伴奏なしのドライボーカルの場合は「ドライ音源です」と伝えると分離をスキップします（`--dry-input`）。
- 手元に `.sug`/`.lrc` や原曲ファイルがある場合は、インストール時に `--reference-dir` で参照フォルダを登録すると自動で高精度比較モードが有効になります。

---

## 📁 リポジトリ構成

```text
agy-vocal-coach/
├── README.md                            # 簡体字中国語ドキュメント
├── README.en.md                         # 英語ドキュメント
├── README.ja.md                         # 日本語ドキュメント（本ファイル）
├── LICENSE                              # MIT License およびサードパーティ謝辞
├── requirements.txt                     # Python 依存パッケージ
├── install.py                           # 依存ゼロのスマートインストーラー＆検証ツール
└── skill/
    ├── SKILL.md                         # vocal-coach スキル手順書
    ├── references/
    │   └── handbook_template.md         # 5 章構成ハンドブックテンプレート＆多言語評価基準
    └── scripts/
        ├── prep_vocal_analysis.py       # オフライン GPU RoFormer 分離＆試聴クリップ生成
        └── pitch_analyze.py             # デュアルモード librosa.pyin ピッチ分析＆自動分割同期
```

---

## ⚙️ 手動インストールと CLI 使用例

スクリプト単体でもコマンドラインツールとして実行可能です：

```bash
# 1. ドライボーカル抽出＆70秒試聴 MP3 分割
python skill/scripts/prep_vocal_analysis.py \
  --input "/path/to/my_cover.mp3" \
  --ref-audio "/path/to/original_song.mp3" \
  --out-dir "./work"

# 2. F0 ピッチ定量分析（.sug / .lrc / .json または自動 VAD）
python skill/scripts/pitch_analyze.py \
  --manifest "./work/prep_manifest.json" \
  --lyrics "/path/to/lyrics.sug" \
  --out-dir "./work"
```

---

## 📄 ライセンス

本プロジェクトは [MIT License](./LICENSE) の下で公開されています。Mel-Band RoFormer 学習済みモデルの著作権は各原作者に帰属し、本リポジトリには同梱されずインストール時に公式リリースからオンデマンド取得されます。
