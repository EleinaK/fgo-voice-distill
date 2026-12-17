# -*- coding: utf-8 -*-
"""为 7 个网页声线生成日语参考音频，并做成 fish-speech 本地参考模板。

步骤：
1. 用 fish.audio API（s2.1-pro-free）为每个声线生成 3 句日语
2. 裁静音 + 峰值归一化到 0.9，保存为 44.1kHz 单声道 wav
3. 写入 <FishAudio>\\fish-speech\\references\\<label>\\ 0X.wav + 0X.lab
"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

KEY = "sk-fish-mDrKzbTxCPYTBrJZarfVe2kgpNpgct5rqVR4fh2agHI"
MODEL = "s2.1-pro-free"
ROOT = Path(__file__).resolve().parent
RAW = ROOT / "ja_ref"
REF_ROOT = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / "references"
SR = 44100
PEAK = 0.90

VOICES = {
    "mortis":            "4ed45d53ee9245d9abf20db5221b19b2",
    "takamatsu":         "73b1537fdc11434b965ad01857438ec6",
    "takamatsu_penguin": "b4f70fdef5f943c2bf43db00e80ad680",
    "anon":              "c5c17c9709384ba9a4b294662a2af0b1",
    "wakaba_a":          "f7bcab14302142eab7b9246746f4b5eb",
    "wakaba_b":          "12bc421f1dfd424f9616da7545fd0aeb",
    "uma_mambo":         "561fcedfdf0e4e1399d1bc4930d50c0e",
}

JP_SENTENCES = [
    "こんにちは。今日はとてもいい天気ですね。一緒に散歩でもどうですか？",
    "私はずっとここであなたを待っていました。やっと会えましたね。",
    "大丈夫、落ち着いて。何があっても、私がそばにいますから。",
]


def tts(voice_id, text, out_path):
    body = json.dumps({"text": text, "reference_id": voice_id, "format": "wav",
                       "temperature": 0.7, "top_p": 0.7}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.fish.audio/v1/tts", data=body,
        headers={"Authorization": f"Bearer {KEY}", "model": MODEL,
                 "Content-Type": "application/json"}, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) < 5000:
                raise RuntimeError(f"too small {len(data)}")
            out_path.write_bytes(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 + attempt * 3)
                continue
            print(f"  [x] HTTP {e.code}")
            return False
        except Exception as e:
            time.sleep(2 + attempt * 2)
    return False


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
    RAW.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label, vid in VOICES.items():
        outdir = RAW / label
        outdir.mkdir(parents=True, exist_ok=True)
        ok = 0
        for i, text in enumerate(JP_SENTENCES):
            wav = outdir / f"{i+1:02d}.wav"
            if wav.exists() and wav.stat().st_size > 5000:
                ok += 1
                continue
            if tts(vid, text, wav):
                ok += 1
                print(f"  [{label}] 0{i+1} ok")
            else:
                print(f"  [{label}] 0{i+1} FAIL")
        summary[label] = ok
    print("[api done]", summary)
    return summary


if __name__ == "__main__":
    main()
