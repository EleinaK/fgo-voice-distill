# -*- coding: utf-8 -*-
"""比较本地克隆结果与网页声线参考的说话人相似度。"""
from pathlib import Path

import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

enc = VoiceEncoder("cpu")
REF = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / "references"
DEMO = Path(__file__).resolve().parent.parent / "outputs" / "distill_demo"
VOICES = ["anon", "mortis", "takamatsu", "takamatsu_penguin",
          "uma_mambo", "wakaba_a", "wakaba_b"]


def emb(p):
    return enc.embed_utterance(preprocess_wav(str(p), source_sr=44100))


print(f"{'voice':20s} {'sim':>6s}")
for v in VOICES:
    refs = sorted((REF / v).glob("*.wav"))
    demo = DEMO / f"{v}.wav"
    if not refs or not demo.exists():
        continue
    c = np.mean([emb(p) for p in refs], axis=0)
    c /= np.linalg.norm(c)
    sim = float(np.dot(c, emb(demo)))
    print(f"{v:20s} {sim:6.3f}")
