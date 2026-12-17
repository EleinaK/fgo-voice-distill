# -*- coding: utf-8 -*-
"""一键流水线：为 5 个中文声线生成语料 → 建 RVC 数据集 → 训练模型。

7 个网页声线里的分类（用户确认）：
- 中文声线（训练 RVC）：mortis、takamatsu_penguin、wakaba_a、wakaba_b、uma_mambo
- 日语声线（fish-speech 模板，已建好）：anon（千早爱音）
- 不要：takamatsu（高松灯 73b1537f...）

运行（后台）：
  <FishAudio>\\fish-speech\\.venv\\Scripts\\python.exe <FGO_VC>\\distill\\run_all.py
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISTILL = ROOT / "distill"
PY_ADSP = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / ".venv" / "Scripts" / "python.exe"
PY_RVC = ROOT / ".venv" / "Scripts" / "python.exe"
LOG = DISTILL / "run_all.log"

VOICES_CN = [
    ("mortis", "4ed45d53ee9245d9abf20db5221b19b2"),
    ("takamatsu_penguin", "b4f70fdef5f943c2bf43db00e80ad680"),
    ("wakaba_a", "f7bcab14302142eab7b9246746f4b5eb"),
    ("wakaba_b", "12bc421f1dfd424f9616da7545fd0aeb"),
    ("uma_mambo", "561fcedfdf0e4e1399d1bc4930d50c0e"),
]
EPOCHS = "120"
BATCH = "4"
TAKES = "2"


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
    dt = time.time() - t0
    log(f"END exit={code} {dt/60:.1f}min")
    return code


def main():
    LOG.write_text("", encoding="utf-8")
    log("=== 开始蒸馏 5 个中文声线 ===")
    results = {}
    for label, vid in VOICES_CN:
        log(f"### {label} 开始 ###")
        # 1. 生成中文语料（已存在会跳过）
        code = sh([PY_ADSP, DISTILL / "batch_tts.py", "--voice", vid,
                   "--label", label, "--takes", TAKES, "--workers", "3"])
        if code != 0:
            log(f"[x] {label} 语料生成失败")
            results[label] = "audio-fail"
            continue
        # 2. 建 RVC 数据集
        code = sh([PY_ADSP, DISTILL / "build_rvc_dataset.py", label])
        if code != 0:
            results[label] = "dataset-fail"
            continue
        # 3. RVC 全套训练
        code = sh([PY_RVC, ROOT / "run_train.py", label,
                   "--epochs", EPOCHS, "--batch", BATCH])
        results[label] = "ok" if code == 0 else f"train-fail({code})"
        log(f"### {label} 完成: {results[label]} ###")
    log("=== 全部完成 ===")
    for k, v in results.items():
        log(f"  {k}: {v}")


if __name__ == "__main__":
    main()
