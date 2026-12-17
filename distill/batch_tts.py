# -*- coding: utf-8 -*-
"""用 fish.audio API（s2.1-pro-free）批量生成蒸馏语料。

用法：
  python batch_tts.py --voice 12bc421f1dfd424f9616da7545fd0aeb --label yuwakumu_a --limit 50
  python batch_tts.py --all --takes 2
"""
import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

KEY = "sk-fish-mDrKzbTxCPYTBrJZarfVe2kgpNpgct5rqVR4fh2agHI"
MODEL = "s2.1-pro-free"
ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus_zh.txt"
OUT_ROOT = ROOT / "audio"
LOG = ROOT / "batch_log.txt"

VOICES = {
    "motis":    "4ed45d53ee9245d9abf20db5221b19b2",
    "takamatsu":"73b1537fdc11434b965ad01857438ec6",
    "takamatsu_penguin": "b4f70fdef5f943c2bf43db00e80ad680",
    "anon":     "c5c17c9709384ba9a4b294662a2af0b1",
    "wakaba_a": "f7bcab14302142eab7b9246746f4b5eb",
    "wakaba_b": "12bc421f1dfd424f9616da7545fd0aeb",
    "uma_mambo":"561fcedfdf0e4e1399d1bc4930d50c0e",
}

lock = threading.Lock()
ok_count = 0
fail_count = 0


def log(msg):
    with lock:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")


def tts(voice_id, text, out_path, temperature=0.75):
    body = json.dumps({"text": text, "reference_id": voice_id, "format": "wav",
                       "temperature": temperature, "top_p": 0.7}).encode("utf-8")
    req = urllib.request.Request(
        "https://api.fish.audio/v1/tts", data=body,
        headers={"Authorization": f"Bearer {KEY}", "model": MODEL,
                 "Content-Type": "application/json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        data = r.read()
    if len(data) < 2000:
        raise RuntimeError(f"audio too small: {len(data)} bytes")
    # 原子写：先写临时文件再改名，避免并发时出现半截 wav
    tmp = out_path.with_name(out_path.name + f".tmp{os.getpid()}_{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, out_path)


def gen_one(voice_id, text, out_path, temperature):
    global ok_count, fail_count
    for attempt in range(3):
        try:
            tts(voice_id, text, out_path, temperature)
            with lock:
                ok_count += 1
            return True
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (429, 500, 502, 503, 504):
                time.sleep(2 + attempt * 3)
                continue
            log(f"[x] HTTP {code} {text[:20]}")
            with lock:
                fail_count += 1
            return False
        except Exception as e:
            time.sleep(2 + attempt * 2)
    log(f"[x] fail {text[:20]}")
    with lock:
        fail_count += 1
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default=None, help="单个声线 ID")
    ap.add_argument("--label", default="single", help="输出子目录名")
    ap.add_argument("--all", action="store_true", help="生成全部 7 个声线")
    ap.add_argument("--takes", type=int, default=1, help="每句生成几次（换温度增加多样性）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    lines = [l.strip() for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        lines = lines[: args.limit]

    jobs = []
    if args.all:
        for label, vid in VOICES.items():
            jobs.append((label, vid))
    else:
        jobs.append((args.label, args.voice))

    ROOT.mkdir(parents=True, exist_ok=True)
    log(f"=== start voices={[j[0] for j in jobs]} lines={len(lines)} takes={args.takes} ===")

    for label, vid in jobs:
        outdir = OUT_ROOT / label
        outdir.mkdir(parents=True, exist_ok=True)
        texts = []
        tasks = []
        for ti in range(args.takes):
            for idx, text in enumerate(lines):
                out = outdir / f"{label}_{ti}_{idx:03d}.wav"
                if out.exists() and out.stat().st_size > 2000:
                    continue
                tag = f"t{ti}_s{idx}"
                tasks.append((text, out, 0.7 + 0.1 * (ti % 3), tag))
                texts.append(tag)
        print(f"### {label}: {len(tasks)} 条待生成 -> {outdir}")
        t0 = time.time()
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(gen_one, vid, t, o, temp) for t, o, temp, _ in tasks]
            for f in as_completed(futs):
                done += 1
                if done % 20 == 0:
                    el = time.time() - t0
                    print(f"  {done}/{len(tasks)}  ok={ok_count} fail={fail_count}  {el:.0f}s", flush=True)
        el = time.time() - t0
        print(f"### {label} 完成 {len(tasks)} 条 用时 {el/60:.1f} 分钟  ok={ok_count} fail={fail_count}")
        log(f"### {label} done tasks={len(tasks)} ok={ok_count} fail={fail_count} elapsed={el:.0f}s")

    print(f"[done] ok={ok_count} fail={fail_count}")


if __name__ == "__main__":
    main()
