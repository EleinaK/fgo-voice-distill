# -*- coding: utf-8 -*-
"""快速版流水线：训剩余 4 个中文声线（语料已全部生成好）。

质量实验结论（mortis 的 e10~e120 检查点对比）：
- 说话人相似度从 e10 到 e120 只提高约 0.02（e10 0.77/0.795，e120 0.79/0.818），基本早饱和
- index-rate 0/0.3/0.5 对相似度无影响 → 保持 0
因此剩余声线用 70 epochs + 前两轮语料（198 条，约 10 分钟音频）训练，时间从 ~4.5h 压到 ~2h。

运行（后台）：
  <FishAudio>\\fish-speech\\.venv\\Scripts\\python.exe <FGO_VC>\\distill\\run_rest.py
"""
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISTILL = ROOT / "distill"
PY_ADSP = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / ".venv" / "Scripts" / "python.exe"
PY_RVC = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = DISTILL / "run_rest.log"

VOICES = ["takamatsu_penguin", "wakaba_a", "wakaba_b", "uma_mambo"]
EPOCHS = "60"
BATCH = "4"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd):
    log("RUN " + " ".join(str(c) for c in cmd))
    t0 = time.time()
    with LOG.open("a", encoding="utf-8") as f:
        p = subprocess.Popen([str(c) for c in cmd], cwd=str(ROOT),
                             stdout=f, stderr=subprocess.STDOUT)
        code = p.wait()
    log(f"END exit={code} {time.time()-t0:.1f}min")
    return code


def main():
    LOG.write_text("", encoding="utf-8")
    log(f"=== 快速版流水线：{VOICES} epochs={EPOCHS} ===")
    results = {}
    for v in VOICES:
        log(f"### {v} 开始 ###")
        # 1. 建数据集（会自动裁到前两轮 take，198 条）
        code = sh([PY_ADSP, DISTILL / "build_rvc_dataset.py", v])
        if code != 0:
            results[v] = "dataset-fail"
            continue
        # 2. 全流程训练（preprocess → f0 → hubert → train → index）
        code = sh([PY_RVC, ROOT / "run_train.py", v, "--epochs", EPOCHS, "--batch", BATCH])
        results[v] = "ok" if code == 0 else f"fail({code})"
        log(f"### {v} 完成: {results[v]} ###")
    log("=== 全部完成 ===")
    for k, v in results.items():
        log(f"  {k}: {v}")


if __name__ == "__main__":
    main()
