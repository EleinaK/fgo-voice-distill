# -*- coding: utf-8 -*-
"""判断每个网页声线"本来适配"的语言：各生成一句中文 + 一句日语，供 ASR/人耳判断。"""
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

KEY = "sk-fish-mDrKzbTxCPYTBrJZarfVe2kgpNpgct5rqVR4fh2agHI"
MODEL = "s2.1-pro-free"
OUT = Path(__file__).resolve().parent / "bilingual"
OUT.mkdir(parents=True, exist_ok=True)

VOICES = {
    "mortis":            "4ed45d53ee9245d9abf20db5221b19b2",
    "takamatsu":         "73b1537fdc11434b965ad01857438ec6",
    "takamatsu_penguin": "b4f70fdef5f943c2bf43db00e80ad680",
    "anon":              "c5c17c9709384ba9a4b294662a2af0b1",
    "wakaba_a":          "f7bcab14302142eab7b9246746f4b5eb",
    "wakaba_b":          "12bc421f1dfd424f9616da7545fd0aeb",
    "uma_mambo":         "561fcedfdf0e4e1399d1bc4930d50c0e",
}
TEXTS = {
    "zh": "今天天气不错，我们出去走走吧。",
    "ja": "今日はいい天気ですね、散歩に行きましょう。",
}


def tts(voice_id, text, out_path):
    body = json.dumps({"text": text, "reference_id": voice_id, "format": "wav",
                       "temperature": 0.7, "top_p": 0.7}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.fish.audio/v1/tts", data=body,
        headers={"Authorization": f"Bearer {KEY}", "model": MODEL,
                 "Content-Type": "application/json"}, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) < 5000:
                raise RuntimeError("too small")
            out_path.write_bytes(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 + attempt * 3)
                continue
            print(f"  [x] HTTP {e.code}")
            return False
        except Exception:
            time.sleep(2 + attempt * 2)
    return False


for label, vid in VOICES.items():
    for lang, text in TEXTS.items():
        out = OUT / f"{label}_{lang}.wav"
        if out.exists() and out.stat().st_size > 5000:
            continue
        ok = tts(vid, text, out)
        print(f"[{label}] {lang} {'ok' if ok else 'FAIL'}")
print("[done]")
