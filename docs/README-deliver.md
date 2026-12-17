# 试听包交付流程（distill 两个新脚本）

一句话：`make_demo_pack.py` 出音频 → `eval_report.py` 出验收报告。
两者都**可以重复跑**，旧的同名文件直接覆盖。

## 0. 前置

| 声线 | 需要什么 | 就绪判据 |
|---|---|---|
| `mortis` / `takamatsu_penguin` / `wakaba_a` / `wakaba_b` / `uma_mambo` | RVC 权重 | `<FGO_VC>\rvc\assets\weights\<声线>.pth` 存在 |
| `anon_ja` | fish-speech 参考模板 | `<FishAudio>\fish-speech\references\anon\*.wav` 存在（已就绪） |

缺 `.pth` 的声线会被打印成 `[skip] ... 缺模型 ...`，不会产出半截音频，也不会让脚本失败。

## 1. 生成试听包

```bat
:: 全部就绪声线（缺模型的自动跳过）：中文 3 句（日常/疑问/情绪）+ anon_ja 日语 2 句
<FGO_VC>\.venv\Scripts\python.exe <FGO_VC>\distill\make_demo_pack.py

:: 先看谁就绪 / 看要跑什么（都不写文件）
... make_demo_pack.py --list
... make_demo_pack.py --dry-run

:: 只跑某几条
... make_demo_pack.py --only mortis --only wakaba_a

:: 训练跑完、8G 卡空出来了才允许上 GPU（默认强制 CPU）
... make_demo_pack.py --gpu
```

- 默认把 `CUDA_VISIBLE_DEVICES=""` 塞进子进程环境，**强制 CPU**——训练占卡时也能跑，只是慢（单句几十秒到几分钟）。
- 输出：`<FGO_VC>\outputs\voices_demo\<声线>\1.wav 2.wav 3.wav` + `manifest.json`（句子原文/语言，验收时算字错率要用）。
- 重跑时本轮没生成的旧 `<n>.wav` 会被清掉，保证目录和 manifest 一致。

## 2. 验收

```bat
:: 全量验收（相似度 + 字错率），出报告
<FGO_VC>\.venv\Scripts\python.exe <FGO_VC>\distill\eval_report.py

:: 只看评估计划，不加载模型
... eval_report.py --dry-run

:: 只算相似度（省时间）/ 只评估部分声线
... eval_report.py --no-asr
... eval_report.py --only mortis --only anon_ja

:: 参考音频多抽几段（默认 12 段，越大越稳也越慢）
... eval_report.py --ref-limit 24
```

- 相似度：`<FishAudio>\fish-speech\.venv\Scripts\python.exe`（resemblyzer，CPU 余弦相似度）。
  参考音频：中文声线用 `<FGO_VC>\distill\audio\<声线>\*.wav`（缺了自动回退 `<FishAudio>\fish-speech\references\<声线>\`），日语用 `...\references\anon\*.wav`。
- 字错率：`<FishAudio>\tools\asr-venv\Scripts\python.exe`（faster-whisper `medium`，CPU int8；中文 zh、日语 ja）。
  中文先用 zhconv 转简体再算（没装 zhconv 就退化成"只保留汉字/字母/数字"的简单归一化）。
- 输出：`<FGO_VC>\outputs\voices_demo\验收报告.md`（声线 / 相似度 / ASR 错字率 / 状态）
  和 `验收数据.json`（原始数值，方便二次处理）。

判定阈值：相似度 ≥0.80 且错字率 ≤15% → ✅ 通过；≥0.70 且 ≤30% → ⚠️ 需调整；其余 ❌ 不合格。

## 3. 验证用的命令（这次已经跑过）

```bat
:: 用现成的 FGO 模型验证调用链（CPU，1 句）
... make_demo_pack.py --only fgo_morgan --max-sentences 1 --out-root <FGO_VC>\outputs\voices_demo\_test

:: 对测试输出跑一遍验收
... eval_report.py --root <FGO_VC>\outputs\voices_demo\_test --no-asr
```

`_test` 目录是临时目录，验证完删掉即可。

## 注意

- 两个脚本都**不改** `voices.json` / `voice_gen.py` / `generate.py` / 训练脚本 / 训练日志 / 权重 / `distill\audio\`。
- 声线清单见 `<FGO_VC>\声线清单.md`；本流程只是它的下游。
- 别边训练边开 GPU 推理（8GB 显存）；要 GPU 时加 `--gpu`，CPU 则什么都不用传。
