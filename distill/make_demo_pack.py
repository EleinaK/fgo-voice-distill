# -*- coding: utf-8 -*-
"""一次性生成"试听包"：5 个中文网页声线各 3 句 + 日语声线 anon_ja 2 句。

输出结构：
  <FGO_VC>\\outputs\\voices_demo\\<声线>\\1.wav  2.wav  3.wav
  <FGO_VC>\\outputs\\voices_demo\\manifest.json   ← 句子原文 + 语言，供 eval_report.py 算字错率

用法（默认强制 CPU：CUDA_VISIBLE_DEVICES=""，训练占卡时也能跑）：
  :: 全部就绪声线（缺 .pth 的自动 [skip]）
  <FGO_VC>\\.venv\\Scripts\\python.exe <FGO_VC>\\distill\\make_demo_pack.py

  :: 只跑一条（可重复 --only）
  ... make_demo_pack.py --only fgo_morgan
  ... make_demo_pack.py --only mortis --only wakaba_a

  :: 临时验证：只生成第 1 句、输出到别的根目录
  ... make_demo_pack.py --only fgo_morgan --max-sentences 1 --out-root <FGO_VC>\\outputs\\voices_demo\\_test

  :: 看完要做什么再决定跑不跑
  ... make_demo_pack.py --list
  ... make_demo_pack.py --dry-run

  :: 训练跑完、GPU 空出来了（显存 8G，别和训练同时开）
  ... make_demo_pack.py --gpu

整体可重复运行：同名文件直接覆盖，多出来的旧 `<n>.wav` 会被清掉，manifest.json 每次重写。
"""
import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
VOICE_GEN = ROOT / "voice_gen.py"
REGISTRY = ROOT / "voices.json"
OUT_ROOT = ROOT / "outputs" / "voices_demo"
WEIGHTS = ROOT / "rvc" / "assets" / "weights"
LOGS = ROOT / "rvc" / "logs"

# 5 个中文网页声线（RVC：Edge-TTS 中文 → 变声）
ZH_VOICES = ["mortis", "takamatsu_penguin", "wakaba_a", "wakaba_b", "uma_mambo"]
# 1 个日语声线（fish-speech 参考模板，不需要 .pth）
JA_VOICES = ["anon_ja"]

# 每个声线 3 句中文：日常 / 疑问 / 情绪
ZH_SENTENCES = [
    "早上好，今天也一起加油吧。",          # 1 日常
    "你刚才说的话，是真心的吗？",          # 2 疑问
    "别担心，我会一直陪在你身边的。",      # 3 情绪
]
# 日语 2 句：日常 / 疑问
JA_SENTENCES = [
    "おはよう。今日も一緒に頑張りましょう。",
    "本当に、そう思ってるの？",
]

MANIFEST = "manifest.json"


def log(msg):
    print(msg, flush=True)


def _utf8_stdio():
    """Windows 控制台默认 GBK，中文会糊成乱码；统一按 UTF-8 输出。"""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_registry():
    return json.loads(REGISTRY.read_text(encoding="utf-8"))


def weight_path(cfg):
    """voices.json 里的 weight 是相对 <FGO_VC> 的路径。"""
    return (ROOT / cfg["weight"]).resolve()


def latest_index(voice):
    d = LOGS / voice
    if not d.is_dir():
        return None
    cands = sorted(d.glob("added_*.index"), key=lambda p: p.stat().st_mtime)
    return cands[-1] if cands else None


def plan(voice, cfg, max_sentences):
    """→ (ready, reason, lang, sentences)"""
    lang = "ja" if voice in JA_VOICES else "zh"
    sents = list(JA_SENTENCES if lang == "ja" else ZH_SENTENCES)
    if max_sentences and max_sentences > 0:
        sents = sents[:max_sentences]
    if cfg["type"] == "fishref":
        return True, "fish-speech 参考模板", lang, sents
    w = weight_path(cfg)
    if not w.is_file():
        return False, f"缺模型 {w}", lang, sents
    return True, f"{w.name}" + ("" if latest_index(voice) else "（无 index，按 voice_gen 默认推理）"), lang, sents


def run_one(voice, text, out, env, timeout):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(PY), str(VOICE_GEN), "--voice", voice, "--text", text, "--out", str(out)]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, env=env, text=True, encoding="utf-8",
                           errors="replace", capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, time.perf_counter() - t0, f"超时（>{timeout}s）"
    dt = time.perf_counter() - t0
    tail = "\n".join((r.stdout or "").strip().splitlines()[-3:])
    if r.returncode != 0 or not out.is_file():
        err = "\n".join((r.stderr or "").strip().splitlines()[-6:]) or tail
        return False, dt, f"exit {r.returncode}\n{err}"
    dev = next((ln.strip() for ln in (r.stdout or "").splitlines() if "当前设备" in ln), "")
    return True, dt, (dev + ("\n" if dev else "") + tail)


def main():
    ap = argparse.ArgumentParser(description="生成试听包（5 中文声线 ×3 句 + anon_ja ×2 句）")
    ap.add_argument("--only", action="append", default=[],
                    help="只跑指定声线 key，可重复传（默认 5 个中文 + anon_ja）")
    ap.add_argument("--max-sentences", type=int, default=0,
                    help="每个声线最多生成几句（0=按默认 3 中文 / 2 日语）")
    ap.add_argument("--out-root", default=str(OUT_ROOT),
                    help=f"输出根目录（默认 {OUT_ROOT}）")
    ap.add_argument("--gpu", action="store_true",
                    help="允许用 GPU（默认强制 CUDA_VISIBLE_DEVICES=\"\" 走 CPU）")
    ap.add_argument("--timeout", type=int, default=900, help="单句超时秒数（默认 900）")
    ap.add_argument("--list", action="store_true", help="只打印声线就绪情况")
    ap.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    args = ap.parse_args()
    _utf8_stdio()

    reg = load_registry()
    out_root = Path(args.out_root)

    voices = args.only or (ZH_VOICES + JA_VOICES)
    for v in voices:
        if v not in reg:
            raise SystemExit(f"[x] voices.json 里没有这个声线: {v}")

    if args.list:
        # 纯列清单：不生成、不写任何文件
        log(f"[python] {PY}")
        log(f"[输出] {out_root}")
        log("")
        for voice in voices:
            ok, reason, lang, sents = plan(voice, reg[voice], args.max_sentences)
            tag = "就绪" if ok else "缺模型"
            log(f"[{tag}] {voice:18s} {reg[voice].get('display', voice):20s} "
                f"{lang} × {len(sents)} 句 — {reason}")
        log("")
        log("[summary] --list 只列清单，不生成音频。去掉 --list 才会跑。")
        return 0

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    if not args.gpu:
        # 强制 CPU：训练在占卡，RVC 推理不许上 GPU
        env["CUDA_VISIBLE_DEVICES"] = ""

    mode = "GPU(允许)" if args.gpu else "CPU(CUDA_VISIBLE_DEVICES=\"\")"
    log(f"[设备] {mode}")
    log(f"[输出] {out_root}")
    if args.dry_run:
        log(f"[python] {PY}")
        log("")

    manifest = {"generated": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "cpu_only": not args.gpu, "voices": {}}
    # 复用已有 manifest 里别的声线，重复跑 --only 时不会把别人的记录抹掉
    old_manifest = {}
    mp = out_root / MANIFEST
    if mp.is_file():
        try:
            old_manifest = json.loads(mp.read_text(encoding="utf-8")).get("voices", {})
        except Exception:
            old_manifest = {}
    manifest["voices"].update(old_manifest)

    ready, skipped, failed = [], [], []
    t_all = time.perf_counter()

    for voice in voices:
        cfg = reg[voice]
        ok, reason, lang, sents = plan(voice, cfg, args.max_sentences)
        display = cfg.get("display", voice)
        if not ok:
            log(f"[skip] {voice:18s} {display} — {reason}")
            skipped.append((voice, reason))
            continue
        ready.append(voice)
        vdir = out_root / voice
        log(f"[gen ] {voice:18s} {display} — {reason}")
        items = []
        for i, text in enumerate(sents, 1):
            wav = vdir / f"{i}.wav"
            if args.dry_run:
                log(f"       [{i}/{len(sents)}] {text}")
                log(f"         → {wav}")
                items.append({"index": i, "text": text, "wav": str(wav)})
                continue
            ok1, dt, info = run_one(voice, text, wav, env, args.timeout)
            if ok1:
                log(f"       [{i}/{len(sents)}] ok {dt:5.1f}s  {text}")
                if info.startswith("当前设备"):
                    log(f"         {info.splitlines()[0]}")
                items.append({"index": i, "text": text, "wav": str(wav)})
            else:
                log(f"       [{i}/{len(sents)}] FAIL {dt:5.1f}s  {text}")
                for line in info.splitlines():
                    log(f"         {line}")
                failed.append((voice, i, info))
        if not args.dry_run:
            if not items:
                # 整条声线全挂：保留上一次的成果和 manifest 记录，别把好文件删了
                log(f"       [warn] {voice} 本轮一句都没成功，保留旧的试听文件不动")
                if voice in old_manifest:
                    manifest["voices"][voice] = old_manifest[voice]
                continue
            # 清掉本轮没用上的旧编号 wav，保证目录和 manifest 一致
            keep = {f"{it['index']}.wav" for it in items}
            if vdir.is_dir():
                for stale in vdir.glob("*.wav"):
                    if re.fullmatch(r"\d+\.wav", stale.name) and stale.name not in keep:
                        stale.unlink()
                        log(f"       [clean] {stale.name}")
            manifest["voices"][voice] = {
                "display": display, "lang": lang, "type": cfg["type"],
                "source": reason, "items": items,
            }

    if args.dry_run:
        log("")
        log(f"[summary] 就绪 {len(ready)}，跳过 {len(skipped)}（dry-run，不写文件）")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log("")
    log(f"[manifest] {mp}")
    log(f"[summary] 就绪 {len(ready)} 条 / 跳过 {len(skipped)} 条 / 失败 {len(failed)} 句 "
        f"/ 总耗时 {time.perf_counter() - t_all:.1f}s")
    for v, why in skipped:
        log(f"  [skip] {v} — {why}")
    for v, i, why in failed:
        log(f"  [fail] {v} 第 {i} 句 — {why.splitlines()[0] if why else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
