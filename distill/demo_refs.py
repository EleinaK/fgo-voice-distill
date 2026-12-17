# -*- coding: utf-8 -*-
"""用本地 fish-speech 1.5.1 测试 7 个新声线模板（日语）。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent / "FishAudio"
REPO = ROOT / "fish-speech"
os.chdir(REPO)
sys.path.insert(0, str(REPO))

import soundfile as sf
import torch

from fish_speech.inference_engine import TTSInferenceEngine
from fish_speech.models.text2semantic.inference import launch_thread_safe_queue
from fish_speech.models.vqgan.inference import load_model as load_decoder_model
from fish_speech.utils.schema import ServeTTSRequest

OUT = Path(__file__).resolve().parent.parent / "outputs" / "distill_demo"
OUT.mkdir(parents=True, exist_ok=True)

VOICES = ["anon", "mortis", "takamatsu", "takamatsu_penguin",
          "uma_mambo", "wakaba_a", "wakaba_b"]
TEXT = "おはよう。今日も一日、一緒に頑張りましょう。"


def main():
    ckpt = REPO / "checkpoints" / "fish-speech-1.5"
    decoder = ckpt / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    precision = torch.bfloat16 if device == "cuda" else torch.float32
    print("[i] loading model ...", flush=True)
    llama_queue = launch_thread_safe_queue(checkpoint_path=ckpt, device=device,
                                           precision=precision, compile=False)
    dec = load_decoder_model(config_name="firefly_gan_vq", checkpoint_path=decoder,
                             device=device)
    engine = TTSInferenceEngine(llama_queue=llama_queue, decoder_model=dec,
                                compile=False, precision=precision)
    for v in VOICES:
        req = ServeTTSRequest(text=TEXT, chunk_length=200, format="wav",
                              references=[], reference_id=v, streaming=False,
                              max_new_tokens=1024, temperature=0.7, top_p=0.7,
                              repetition_penalty=1.2)
        audio = sr = None
        for res in engine.inference(req):
            if res.code == "final":
                sr, audio = res.audio
            elif res.code == "error":
                print(f"[x] {v}: {res.error}", flush=True)
                break
        if audio is None:
            continue
        out = OUT / f"{v}.wav"
        sf.write(str(out), audio, sr)
        print(f"[ok] {out.name}  {len(audio)/sr:.2f}s", flush=True)


if __name__ == "__main__":
    main()
