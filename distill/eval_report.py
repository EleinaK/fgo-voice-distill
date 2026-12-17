# -*- coding: utf-8 -*-
"""试听包验收：说话人相似度（resemblyzer）+ ASR 字错率（faster-whisper），出 markdown 报告。

父进程只做调度（纯标准库，随便哪个 python 都能跑它），两件重活各自丢进对应 venv：
  · 相似度：<FishAudio>\\fish-speech\\.venv\\Scripts\\python.exe   （有 resemblyzer）
  · 字错率：<FishAudio>\\tools\\asr-venv\\Scripts\\python.exe       （有 faster-whisper + zhconv）

用法：
  :: 先跑 make_demo_pack.py 生成 outputs\\voices_demo\\<声线>\\*.wav + manifest.json，再验收
  <FGO_VC>\\.venv\\Scripts\\python.exe <FGO_VC>\\distill\\eval_report.py

  ... eval_report.py --dry-run                    # 只打印将要评估什么，不加载模型
  ... eval_report.py --only mortis --only anon_ja  # 只评估部分声线
  ... eval_report.py --no-asr                     # 只算相似度（快）
  ... eval_report.py --root <FGO_VC>\\outputs\\voices_demo\\_test   # 评估任意目录
  ... eval_report.py --ref-limit 24               # 参考音频多抽几段（更稳，更慢）

输出：
  <FGO_VC>\\outputs\\voices_demo\\验收报告.md
  <FGO_VC>\\outputs\\voices_demo\\验收数据.json
"""
import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "voices.json"
DEFAULT_ROOT = ROOT / "outputs" / "voices_demo"
DISTILL_AUDIO = ROOT / "distill" / "audio"
FISH_REFS = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / "references"
FISH_PY = Path(__file__).resolve().parent.parent.parent / "FishAudio" / "fish-speech" / ".venv" / "Scripts" / "python.exe"
ASR_PY = Path(r"<FishAudio>\tools\asr-venv\Scripts\python.exe")
ASR_MODELS = Path(r"<FishAudio>\tools\asr-models")
ASR_MODEL = "medium"

ZH_VOICES = ["mortis", "takamatsu_penguin", "wakaba_a", "wakaba_b", "uma_mambo"]
JA_VOICES = ["anon_ja"]
MANIFEST = "manifest.json"

# 状态阈值：相似度（resemblyzer 余弦，同人一般 0.75~0.95）
SIM_OK, SIM_WARN = 0.80, 0.70
# 字错率（归一化 CER）
CER_OK, CER_WARN = 0.15, 0.30


# ---------------------------------------------------------------- 公共小工具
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
    try:
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    except Exception:
        return {}


def ref_dir_for(voice):
    """中文声线：distill\\audio\\<声线>\\*.wav；日语声线：fish-speech\\references\\<名>\\*.wav。"""
    cands = []
    if voice in JA_VOICES:
        cands.append(FISH_REFS / voice)
        cands.append(FISH_REFS / voice.replace("_ja", ""))
    else:
        cands.append(DISTILL_AUDIO / voice)
        cands.append(FISH_REFS / voice)
    for d in cands:
        if d.is_dir() and any(d.glob("*.wav")):
            return d
    return None


def collect(root, only):
    """→ {voice: {lang, type, display, files:[{wav, text}]}}；优先读 manifest.json 里的句子原文。"""
    mp = root / MANIFEST
    man = {}
    if mp.is_file():
        try:
            man = json.loads(mp.read_text(encoding="utf-8")).get("voices", {})
        except Exception as exc:
            log(f"[warn] manifest.json 读不动（{exc}），退化成按目录扫描（字错率会缺原文）")

    reg = load_registry()
    voices = {}
    for d in sorted(p for p in root.glob("*") if p.is_dir()):
        v = d.name
        if v.startswith("_"):
            continue
        if only and v not in only:
            continue
        wavs = sorted(d.glob("*.wav"), key=lambda p: (len(p.stem), p.stem))
        if not wavs:
            continue
        entry = man.get(v, {})
        texts = {it["index"]: it.get("text") for it in entry.get("items", []) if it.get("index")}
        lang = entry.get("lang") or ("ja" if v in JA_VOICES else "zh")
        files = []
        for w in wavs:
            idx = int(w.stem) if w.stem.isdigit() else None
            files.append({"wav": str(w), "index": idx, "text": texts.get(idx)})
        voices[v] = {"lang": lang, "files": files,
                     "display": (reg.get(v, {}) or {}).get("display", entry.get("display", v)),
                     "source": entry.get("source", "")}
    for v in (only or []):
        if v not in voices:
            log(f"[skip] {v} — {root / v} 下没有 wav（还没生成？先跑 make_demo_pack.py）")
    return voices


def _venv_ok(p):
    return p.is_file()


def run_worker(script, python, task, tmpdir, tag):
    """把任务丢给对应 venv 的子进程；返回结果 dict（失败返回 {}）。"""
    if not _venv_ok(python):
        log(f"[x] {tag}: 找不到解释器 {python}")
        return {}
    tp = Path(tmpdir) / f"task_{tag}.json"
    rp = Path(tmpdir) / f"res_{tag}.json"
    tp.write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_VISIBLE_DEVICES"] = ""          # 一律 CPU，别抢训练的卡
    env["HF_HUB_OFFLINE"] = "1"
    cmd = [str(python), str(script), f"--{tag}-worker", "--task", str(tp), "--out", str(rp)]
    log(f"[{tag}] {python.name} {script.name}  （CPU）")
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, text=True, encoding="utf-8", errors="replace",
                       capture_output=True)
    for line in (r.stdout or "").strip().splitlines():
        log(f"  [{tag}] {line}")
    for line in (r.stderr or "").strip().splitlines()[-8:]:
        log(f"  [{tag}!] {line}")
    if r.returncode != 0 or not rp.is_file():
        log(f"[x] {tag} 失败 exit={r.returncode}（{time.perf_counter() - t0:.0f}s）")
        return {}
    log(f"[{tag}] 完成 {time.perf_counter() - t0:.0f}s")
    return json.loads(rp.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- 子进程 worker
def sim_worker(args):
    import numpy as np
    from resemblyzer import VoiceEncoder, preprocess_wav
    import soundfile as sf

    task = json.loads(Path(args.task).read_text(encoding="utf-8"))
    enc = VoiceEncoder("cpu")

    def emb(path):
        try:
            ifo = sf.info(str(path))
            sr = ifo.samplerate
        except Exception:
            sr = 44100
        return enc.embed_utterance(preprocess_wav(str(path), source_sr=sr))

    out = {}
    for voice, spec in task["voices"].items():
        ref_dir = spec.get("ref_dir")
        limit = spec.get("ref_limit", 12)
        rec = {"ref_dir": ref_dir, "n_ref": 0, "files": [], "sim_mean": None}
        if not ref_dir:
            out[voice] = rec
            print(f"{voice}: 没有参考音频，跳过相似度")
            continue
        refs = sorted(Path(ref_dir).glob("*.wav"))
        if limit and len(refs) > limit:                     # 等距抽样，结果可复现
            step = len(refs) / float(limit)
            refs = [refs[int(i * step)] for i in range(limit)]
        if not refs:
            out[voice] = rec
            continue
        c = np.mean([emb(p) for p in refs], axis=0)
        c /= max(1e-8, float(np.linalg.norm(c)))
        rec["n_ref"] = len(refs)
        for f in spec["files"]:
            try:
                sim = float(np.dot(c, emb(f["wav"])))
            except Exception as exc:
                print(f"{voice}: {Path(f['wav']).name} 相似度失败 {exc}")
                continue
            rec["files"].append({"wav": f["wav"], "sim": round(sim, 4)})
        if rec["files"]:
            rec["sim_mean"] = round(float(np.mean([x["sim"] for x in rec["files"]])), 4)
        print(f"{voice}: refs={rec['n_ref']} sim_mean={rec['sim_mean']}")
        out[voice] = rec
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


def asr_worker(args):
    import re
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    try:
        import zhconv
    except Exception:
        zhconv = None

    KEEP_ZH = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
    KEEP_JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fffA-Za-z0-9]")

    def norm(s, lang):
        if lang == "zh" and zhconv is not None:
            s = zhconv.convert(s, "zh-cn")                  # 繁体 → 简体
        keep = KEEP_ZH if lang == "zh" else KEEP_JA
        return "".join(keep.findall(s)).lower()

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

    task = json.loads(Path(args.task).read_text(encoding="utf-8"))
    model = WhisperModel(task.get("asr_model", ASR_MODEL), device="cpu",
                         compute_type="int8", download_root=str(ASR_MODELS))
    out = {}
    for voice, spec in task["voices"].items():
        lang = spec.get("lang", "zh")
        rec = {"lang": lang, "files": [], "cer_mean": None, "zhconv": zhconv is not None}
        for f in spec["files"]:
            segs, _info = model.transcribe(load16(f["wav"]), language=lang, beam_size=5,
                                           vad_filter=False, condition_on_previous_text=False)
            hyp = "".join(s.text for s in segs).strip()
            item = {"wav": f["wav"], "hyp": hyp, "cer": None}
            if f.get("text"):
                exp, h = norm(f["text"], lang), norm(hyp, lang)
                item["cer"] = round(ed(exp, h) / max(1, len(exp)), 4)
                item["text"] = f["text"]
            rec["files"].append(item)
            cer_s = "-" if item["cer"] is None else "{:.1f}%".format(item["cer"] * 100)
            print("{} {} CER={}  {}".format(voice, Path(f["wav"]).name, cer_s, hyp))
        cers = [x["cer"] for x in rec["files"] if x["cer"] is not None]
        if cers:
            rec["cer_mean"] = round(float(np.mean(cers)), 4)
        out[voice] = rec
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- 报告
def status_of(sim, cer):
    if sim is None and cer is None:
        return "❌ 无数据"
    if sim is None:
        return ("✅ 通过" if cer <= CER_OK else "⚠️ 需调整" if cer <= CER_WARN else "❌ 不合格") + "（仅 ASR）"
    if cer is None:
        return ("✅ 通过" if sim >= SIM_OK else "⚠️ 需调整" if sim >= SIM_WARN else "❌ 不合格") + "（仅相似度）"
    if sim >= SIM_OK and cer <= CER_OK:
        return "✅ 通过"
    if sim >= SIM_WARN and cer <= CER_WARN:
        return "⚠️ 需调整"
    return "❌ 不合格"


def fmt_pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def fmt_sim(x):
    return "—" if x is None else f"{x:.3f}"


def write_report(root, rows, sim, asr, args, gen_stamp, elapsed, cpu_only=None):
    display_order = [v for v in (ZH_VOICES + JA_VOICES) if v in rows]
    display_order += [v for v in rows if v not in display_order]
    lines = []
    lines.append("# 试听包验收报告\n")
    lines.append(f"- 生成时间：{_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"- 试听目录：`{root}`")
    batch = gen_stamp or "（未读到 manifest.json）"
    if cpu_only is True:
        batch += "，强制 CPU 生成"
    elif cpu_only is False:
        batch += "，GPU 生成"
    lines.append(f"- 生成批次：{batch}")
    lines.append(f"- 相似度：resemblyzer `VoiceEncoder(cpu)` 余弦相似度；参考音频等距抽样 "
                 f"{args.ref_limit} 段取质心（中文用 `distill\\audio\\<声线>\\*.wav`，"
                 "日语用 `<FishAudio>\\fish-speech\\references\\anon\\*.wav`）")
    lines.append(f"- 字错率：faster-whisper `{ASR_MODEL}`（CPU / int8）识别 → 归一化后 "
                 "Levenshtein 距离 ÷ 参考字数；中文优先用 zhconv 简体归一化")
    lines.append(f"- 判定：相似度 ≥{SIM_OK:.2f} 且错字率 ≤{CER_OK * 100:.0f}% → ✅ 通过；"
                 f"≥{SIM_WARN:.2f} 且 ≤{CER_WARN * 100:.0f}% → ⚠️ 需调整；其余 → ❌ 不合格")
    lines.append(f"- 评估耗时：{elapsed:.0f}s\n")
    lines.append("| 声线 | 显示名 | 语言 | 相似度 | ASR 错字率 | 状态 |")
    lines.append("|---|---|---|---|---|---|")
    for v in display_order:
        r = rows[v]
        s = (sim.get(v) or {}).get("sim_mean")
        c = (asr.get(v) or {}).get("cer_mean")
        lines.append(f"| `{v}` | {r['display']} | {r['lang']} | {fmt_sim(s)} | "
                     f"{fmt_pct(c)} | {status_of(s, c)} |")
    lines.append("")
    lines.append("## 逐句明细\n")
    lines.append("| 声线 | 文件 | 相似度 | 错字率 | 参考文本 | ASR 识别 |")
    lines.append("|---|---|---|---|---|---|")
    for v in display_order:
        sfiles = {Path(f["wav"]).name: f for f in (sim.get(v) or {}).get("files", [])}
        afiles = {Path(f["wav"]).name: f for f in (asr.get(v) or {}).get("files", [])}
        names = sorted(set(sfiles) | set(afiles), key=lambda n: (len(n), n))
        for n in names:
            sf_, af_ = sfiles.get(n, {}), afiles.get(n, {})
            ref = (af_.get("text") or "").replace("|", "\\|")
            hyp = (af_.get("hyp") or "").replace("|", "\\|")
            lines.append(f"| `{v}` | `{n}` | {fmt_sim(sf_.get('sim'))} | "
                         f"{fmt_pct(af_.get('cer'))} | {ref} | {hyp} |")
    lines.append("")
    missing = [v for v in (ZH_VOICES + JA_VOICES) if v not in rows]
    if missing:
        lines.append("## 未就绪（没有试听音频，未参与验收）\n")
        for v in missing:
            why = ("fish-speech 模板，还没生成" if v in JA_VOICES
                   else "缺 `rvc\\assets\\weights\\" + v + ".pth`，或还没生成")
            lines.append(f"- `{v}`：`{root / v}` 下没有 wav（{why}）")
        lines.append("")
    lines.append("---\n")
    lines.append("> 全部数值都是 CPU 跑出来的（`CUDA_VISIBLE_DEVICES=\"\"`），不影响同时进行的训练。")
    lines.append("> 重新验收：先 `make_demo_pack.py`，再 `eval_report.py`。")
    out = root / "验收报告.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description="试听包验收：相似度 + ASR 字错率 → 验收报告.md")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="试听包根目录")
    ap.add_argument("--only", action="append", default=[], help="只评估指定声线，可重复")
    ap.add_argument("--ref-limit", type=int, default=12, help="每个声线抽多少段参考音频（默认 12）")
    ap.add_argument("--no-sim", action="store_true", help="跳过相似度")
    ap.add_argument("--no-asr", action="store_true", help="跳过 ASR 字错率")
    ap.add_argument("--dry-run", action="store_true", help="只打印评估计划，不加载模型")
    ap.add_argument("--fish-python", default=str(FISH_PY), help="resemblyzer 所在的 python")
    ap.add_argument("--asr-python", default=str(ASR_PY), help="faster-whisper 所在的 python")
    # worker 内部参数
    ap.add_argument("--sim-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--asr-worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--task", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    _utf8_stdio()

    if args.sim_worker:
        return sim_worker(args) or 0
    if args.asr_worker:
        return asr_worker(args) or 0

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"[x] 目录不存在: {root}（先跑 make_demo_pack.py）")

    voices = collect(root, args.only)
    if not voices:
        raise SystemExit(f"[x] {root} 下没有任何 <声线>/*.wav，先跑 make_demo_pack.py")

    gen_stamp, cpu_only = None, None
    mp = root / MANIFEST
    if mp.is_file():
        try:
            _man = json.loads(mp.read_text(encoding="utf-8"))
            gen_stamp = _man.get("generated")
            cpu_only = _man.get("cpu_only")
        except Exception:
            gen_stamp = None

    # 组装两件重活的任务清单
    sim_task, asr_task = {}, {}
    for v, rec in voices.items():
        rd = ref_dir_for(v)
        files = [{"wav": f["wav"], "index": f["index"], "text": f.get("text")} for f in rec["files"]]
        sim_task[v] = {"ref_dir": str(rd) if rd else None, "ref_limit": args.ref_limit,
                       "files": [{"wav": f["wav"]} for f in files]}
        asr_task[v] = {"lang": rec["lang"], "files": files}

    log(f"[验收] 目录 {root}")
    log(f"[验收] 声线 {len(voices)} 条：" + "、".join(voices))
    for v, rec in voices.items():
        rd = ref_dir_for(v)
        with_text = sum(1 for f in rec["files"] if f.get("text"))
        log(f"  {v:18s} lang={rec['lang']:2s} wav={len(rec['files'])} 有原文={with_text} "
            f"参考={'—' if not rd else rd}")
    if args.dry_run:
        log("[dry-run] 不加载模型、不写报告。去掉 --dry-run 即开始评估。")
        return 0

    t0 = time.perf_counter()
    sim, asr = {}, {}
    with tempfile.TemporaryDirectory(prefix="voices_demo_eval_") as td:
        if not args.no_sim:
            sim = run_worker(Path(__file__).resolve(), Path(args.fish_python),
                             {"voices": sim_task}, td, "sim")
        if not args.no_asr:
            asr = run_worker(Path(__file__).resolve(), Path(args.asr_python),
                             {"voices": asr_task, "asr_model": ASR_MODEL}, td, "asr")

    elapsed = time.perf_counter() - t0
    rep = write_report(root, voices, sim, asr, args, gen_stamp, elapsed, cpu_only)
    (root / "验收数据.json").write_text(
        json.dumps({"generated": _dt.datetime.now().isoformat(timespec="seconds"),
                    "root": str(root), "voices": voices, "sim": sim, "asr": asr},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"[done] {rep}  （{elapsed:.0f}s）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
