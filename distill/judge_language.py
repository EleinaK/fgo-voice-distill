# -*- coding: utf-8 -*-
"""判断每个声线适配语言：ASR 字错率（中文/日语）+ 语言识别结果。"""
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

D = Path(__file__).resolve().parent / "bilingual"
MODEL_ROOT = str(Path(__file__).resolve().parent.parent.parent / "FishAudio" / "tools" / "asr-models")

TEXTS = {
    "zh": "今天天气不错，我们出去走走吧。",
    "ja": "今日はいい天気ですね、散歩に行きましょう。",
}
VOICES = ["mortis", "takamatsu", "takamatsu_penguin", "anon",
          "wakaba_a", "wakaba_b", "uma_mambo"]

KEEP_ZH = re.compile(r"[\u4e00-\u9fff]")
KEEP_JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def norm(s, lang):
    pat = KEEP_ZH if lang == "zh" else KEEP_JA
    return "".join(pat.findall(s))


def ed(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load16(p):
    d, sr = sf.read(str(p), dtype="float32", always_2d=True)
    m = d.mean(axis=1)
    if sr != 16000:
        n = int(len(m) * 16000 / sr)
        m = np.interp(np.linspace(0, 1, n, endpoint=False),
                      np.linspace(0, 1, len(m), endpoint=False), m).astype(np.float32)
    return m


model = WhisperModel("medium", device="cpu", compute_type="int8",
                     download_root=MODEL_ROOT)

print(f"{'声线':20s} {'中文CER':>8s} {'日语CER':>8s} {'中文句识别语言':>14s} {'日语句识别语言':>14s}")
rows = []
for v in VOICES:
    rec = {"voice": v}
    for lang in ("zh", "ja"):
        p = D / f"{v}_{lang}.wav"
        if not p.exists():
            rec[lang] = None
            continue
        segs, info = model.transcribe(load16(p), language=None, beam_size=5,
                                      vad_filter=False, condition_on_previous_text=False)
        hyp = "".join(s.text for s in segs)
        ref = norm(TEXTS[lang], lang)
        h = norm(hyp, lang)
        cer = ed(ref, h) / max(1, len(ref))
        rec[lang] = (cer, info.language, info.language_probability, hyp)
    zh = rec.get("zh")
    ja = rec.get("ja")
    zh_s = f"{zh[0]*100:5.1f}%/{zh[1]}" if zh else "-"
    ja_s = f"{ja[0]*100:5.1f}%/{ja[1]}" if ja else "-"
    det_zh = f"{zh[1]}({zh[2]:.2f})" if zh else "-"
    det_ja = f"{ja[1]}({ja[2]:.2f})" if ja else "-"
    print(f"{v:20s} {zh_s:>8s} {ja_s:>8s} {det_zh:>14s} {det_ja:>14s}")
    rows.append(rec)

print("\n=== 详细识别文本 ===")
for r in rows:
    for lang in ("zh", "ja"):
        if r[lang]:
            cer, dlang, prob, hyp = r[lang]
            print(f"{r['voice']:18s} {lang} CER={cer*100:5.1f}% det={dlang}({prob:.2f}) hyp={hyp}")
