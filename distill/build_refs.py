# -*- coding: utf-8 -*-
"""把日语参考音频做成 fish-speech 参考模板（裁静音/归一化/写 .lab）。"""
from pathlib import Path

import numpy as np
import soundfile as sf

RAW = Path(__file__).resolve().parent / "ja_ref"
REF_ROOT = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / "references"
SR = 44100
PEAK = 0.90

JP_SENTENCES = [
    "こんにちは。今日はとてもいい天気ですね。一緒に散歩でもどうですか？",
    "私はずっとここであなたを待っていました。やっと会えましたね。",
    "大丈夫、落ち着いて。何があっても、私がそばにいますから。",
]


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
    voiced = np.where(db > max(top - 42.0, -52.0))[0]
    hop = int(sr * 0.02)
    if len(voiced) == 0:
        return mono
    start = max(0, int(voiced[0] * hop - 0.08 * sr))
    end = min(len(mono), int((voiced[-1] + 1) * hop + 0.15 * sr))
    return mono[start:end]


def main():
    total = 0
    for voice_dir in sorted(RAW.iterdir()):
        if not voice_dir.is_dir():
            continue
        label = voice_dir.name
        outdir = REF_ROOT / label
        outdir.mkdir(parents=True, exist_ok=True)
        dur_sum = 0.0
        n = 0
        for i in range(3):
            src = voice_dir / f"{i+1:02d}.wav"
            if not src.exists():
                continue
            data, sr = sf.read(str(src), dtype="float32", always_2d=True)
            if sr != SR:
                print(f"  [warn] {label} {src.name} sr={sr}")
                continue
            mono = data.mean(axis=1)
            mono = trim(mono, sr)
            peak = float(np.max(np.abs(mono)))
            if peak <= 1e-5:
                continue
            if peak > PEAK:
                mono = mono * (PEAK / peak)
            stem = f"{n+1:02d}"
            sf.write(str(outdir / f"{stem}.wav"), mono, SR, subtype="PCM_16")
            (outdir / f"{stem}.lab").write_text(JP_SENTENCES[i] + "\n", encoding="utf-8")
            dur_sum += len(mono) / SR
            n += 1
        print(f"[{label}] {n} 段  {dur_sum:.1f}s -> {outdir}")
        total += 1
    print(f"[done] {total} 个模板")


if __name__ == "__main__":
    main()
