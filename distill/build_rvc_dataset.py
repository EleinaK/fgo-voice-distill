# -*- coding: utf-8 -*-
"""把 distill/audio/<label> 的云端音频整理成 RVC 数据集 rvc/dataset/<char>。

- 轻裁首尾静音
- 统一 44.1kHz 单声道 16bit
- 太短的（<1s）丢弃
用法：python build_rvc_dataset.py <label> [--char rvc名字]
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "distill" / "audio"
DATASET = ROOT / "rvc" / "dataset"
SR = 44100


def frames_db(mono, sr, win=0.02):
    hop = max(1, int(sr * win))
    n = len(mono) // hop
    if n == 0:
        return np.array([-120.0])
    block = mono[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(block**2, axis=1))
    return 20 * np.log10(rms + 1e-12)


def trim(mono, sr):
    db = frames_db(mono, sr)
    top = float(np.percentile(db, 95))
    voiced = np.where(db > max(top - 40.0, -55.0))[0]
    hop = int(sr * 0.02)
    if len(voiced) == 0:
        return mono
    start = max(0, int(voiced[0] * hop - 0.05 * sr))
    end = min(len(mono), int((voiced[-1] + 1) * hop + 0.1 * sr))
    return mono[start:end]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("--char", default=None)
    args = ap.parse_args()
    label = args.label
    char = args.char or label
    src = AUDIO / label
    dst = DATASET / char
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    n = 0
    total = 0.0
    files = sorted(src.glob("*.wav"))
    for p in files:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr != SR:
            continue
        mono = data.mean(axis=1)
        if len(mono) / sr < 1.0:
            continue
        mono = trim(mono, sr)
        peak = float(np.max(np.abs(mono)))
        if peak <= 1e-5:
            continue
        if peak > 0.98:
            mono = mono * (0.98 / peak)
        out = dst / p.name
        sf.write(str(out), mono, SR, subtype="PCM_16")
        n += 1
        total += len(mono) / SR
    print(f"[ok] {label} -> {dst}: {n} 个文件, {total/60:.1f} 分钟")


if __name__ == "__main__":
    main()
