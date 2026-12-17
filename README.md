# FGO 角色语音 · 语料蒸馏与数据构建（Distill）

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white) ![License MIT](https://img.shields.io/badge/license-MIT-green)

用 fish-speech / 云端 TTS 生成中文语料与日文参考，**蒸馏**出 RVC 训练集、统一声线参考库，并产出可量化的试听验收报告（音色相似度 + ASR 字错率）。

> 同系列项目：[fgo-voice-rvc](https://github.com/EleinaK/fgo-voice-rvc)（RVC 变声）· [fgo-voice-fishspeech](https://github.com/EleinaK/fgo-voice-fishspeech)（fish-speech 模板）· [fgo-voice-finetune](https://github.com/EleinaK/fgo-voice-finetune)（fish-speech 微调）

## 流程一览

```text
make_corpus.py      → corpus_zh.txt（中文台词语料）
batch_tts.py        → audio/<voice>/*.wav（批量合成，含云端/本地）
build_rvc_dataset.py→ rvc/dataset/<voice>/（RVC 训练集：切段、响度、去静音）
gen_ja_ref / build_refs → fish-speech references/（日语参考库）
gen_bilingual.py    → bilingual/（双语对照素材）
gen_demos.py / demo_refs.py → 试听样例
make_demo_pack.py   → outputs/voices_demo/<voice>/*.wav + manifest.json（3 句：日常/疑问/情绪）
eval_report.py      → outputs/voices_demo/验收报告.md + 验收数据.json（相似度 + 字错率）
```

## 这里有什么

```text
distill/
  make_corpus.py / batch_tts.py / build_rvc_dataset.py
  gen_ja_ref.py / build_refs.py     日语参考与 RVC 参考池
  gen_bilingual.py / judge_language.py
  gen_demos.py / demo_refs.py / check_sim.py
  make_demo_pack.py / eval_report.py   试听包与验收
  corpus_zh.txt                      中文语料（236 句级·4.5 KB）
  run_all.py / run_rest.py            流程编排
docs/
  README-deliver.md                   试听包交付流程的详细说明
```

**不随仓库分发**：`distill/audio/`（1386 个 wav）、`bilingual/`、`ja_ref/`、`outputs/`、运行日志、模型权重。

## 环境要求

- Windows 11 x64
- fish-speech 1.5.1 的 venv（含 `resemblyzer`，用作音色相似度）
- ASR 评估环境：`faster-whisper`（medium，CPU int8）+ `zhconv`（中文转简体）
- RVC 权重与 `voices.json`/`voice_gen.py` 来自 [fgo-voice-rvc](https://github.com/EleinaK/fgo-voice-rvc)
- 参考音频来源：`distill/audio/<声线>/*.wav`（自备；不随仓库）

## 目录约定

「**本仓库根目录 = 原来的 FGO_VC 根目录**」，`distill/` 是其子目录：

```text
<FGO_VC>/                       ← 本仓库根（与 fgo-voice-rvc / fgo-voice-finetune 同根使用）
├── distill/                    ← 本仓库内容
├── voices.json / voice_gen.py  ← 来自 fgo-voice-rvc
├── rvc/                        ← RVC 主程序与权重（自备）
├── outputs/                    ← 生成结果
└── ...
<FGO_VC>/../FishAudio/fish-speech/           ← fish-speech 1.5.1（自备）
<FGO_VC>/../FishAudio/tools/asr-venv/...     ← ASR 环境（自备）
<FGO_VC>/../FishAudio/tools/asr-models       ← Whisper 模型缓存（自备）
```

脚本用 `Path(__file__).resolve().parent`（distill 目录）和 `parent.parent`（FGO_VC 根）定位，无硬编码本机路径。

## 快速开始

```powershell
# 试听包 + 验收（最常用，见 docs/README-deliver.md）
.\FGO_VC\.venv\Scripts\python.exe distill\make_demo_pack.py      # 默认强制 CPU；--gpu 才用显卡
.\FGO_VC\.venv\Scripts\python.exe distill\eval_report.py         # 相似度 + 字错率 → 验收报告

# 数据蒸馏主线
.\FishAudio\fish-speech\.venv\Scripts\python.exe distill\make_corpus.py
.\FishAudio\fish-speech\.venv\Scripts\python.exe distill\batch_tts.py
.\FishAudio\fish-speech\.venv\Scripts\python.exe distill\build_rvc_dataset.py
```

验收判定（`eval_report.py` 内置）：

| 相似度 | 字错率 | 结论 |
| --- | --- | --- |
| ≥ 0.80 | ≤ 15% | ✅ 通过 |
| ≥ 0.70 | ≤ 30% | ⚠️ 需调整 |
| 其余 | 其余 | ❌ 不合格 |

## 说明

- 相似度：resemblyzer，候选音频嵌入与参考说话人质心的余弦相似度（默认取前 12 段参考）
- 字错率：faster-whisper `medium`（CPU int8）；中文先 zhconv 转简体再算（没装则退化归一化）
- 缺 `.pth` 的声线会被打印 `[skip] ... 缺模型`，不会产出半截音频
- 重跑 `make_demo_pack.py` 会清掉本轮未生成的旧 `<n>.wav`，保证目录与 manifest 一致
- 原机 README-deliver.md 中的路径已替换为相对说明；步骤与阈值保持原样

## 许可与声明

- 本仓库脚本与文档：MIT（见 [LICENSE](LICENSE)）
- fish-speech：Apache-2.0；RVC：MIT；faster-whisper / zhconv：各自许可
- 《Fate/Grand Order》与角色语音素材版权归原权利方所有；本项目仅供学习研究，禁止商用、禁止伪造他人声音或用于诈骗
