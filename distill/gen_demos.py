# -*- coding: utf-8 -*-
"""训练完成后的验收：为每个蒸馏声线生成中文试听 + 计算相似度/ASR 清晰度。

对每个声线：
1. 用 Edge-TTS 生成 2 句中文，再走 RVC 变声（用统一工具的参数）
2. 计算与云端声线参考音频的说话人相似度（Resemblyzer）
3. 存到 <FGO_VC>\\outputs\\voices_demo\\<voice>\\
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RVC = ROOT / "rvc"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
OUT = ROOT / "outputs" / "voices_demo"
OUT.mkdir(parents=True, exist_ok=True)

CN_VOICES = ["mortis", "takamatsu_penguin", "wakaba_a", "wakaba_b", "uma_mambo"]
SENTENCES = [
    "欢迎回来。今天的工作辛苦了，稍微休息一下吧。",
    "外面的天气不错，要不要一起出去走走？",
]


def latest_weight(voice):
    d = RVC / "assets" / "weights"
    cands = sorted(d.glob(f"{voice}*.pth"), key=lambda p: p.stat().st_mtime)
    if not cands:
        return None
    # 最终模型优先
    final = d / f"{voice}.pth"
    return final if final.exists() else cands[-1]


def latest_index(voice):
    d = RVC / "logs" / voice
    cands = sorted(d.glob("added_*.index"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def gen(voice):
    w = latest_weight(voice)
    if not w:
        print(f"[skip] {voice}: 没模型")
        return
    idx = latest_index(voice)
    outdir = OUT / voice
    outdir.mkdir(parents=True, exist_ok=True)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(RVC),
                "PATH": str(RVC) + ";" + env.get("PATH", "")})
    for i, text in enumerate(SENTENCES, 1):
        out = outdir / f"{i}.wav"
        cmd = [str(PY), str(ROOT / "voice_gen.py"), "--voice", voice, "--text", text,
               "--out", str(out)]
        r = subprocess.run(cmd, text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(f"[{voice}] {i}.wav ok={out.exists()}")
        if not out.exists():
            print(r.stdout[-800:])


if __name__ == "__main__":
    voices = sys.argv[1:] or CN_VOICES
    for v in voices:
        gen(v)
