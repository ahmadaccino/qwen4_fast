#!/usr/bin/env python3
"""Benchmark driver used for the RTX 4090 (sm_89) speed-up campaign.

Two suites:
  suite16   - the 16-prompt cold A2A prompt suite from bench_a2a_strata.build_16_prompts(),
              tokenized with the repo's chat template (enable_thinking=False), run
              directly through qwen4_fast_iq with --ids-file in --mode hybrid-both.
  humaneval - HumanEval-164 via tools/eval_accuracy.py with arbitrary engine flags.

Every number is written to a JSON receipt next to the raw stdout log so charts can
be checked against saved logs.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_tok(tok_dir: str):
    from serve import LightweightQwen4Tokenizer

    return LightweightQwen4Tokenizer(Path(tok_dir))


def encode_suite16(tok):
    import bench_a2a_strata as a2a

    prompts = a2a.build_16_prompts()
    out = []
    for p in prompts:
        text = tok.apply_chat_template(
            [{"role": "user", "content": p["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=False,
        )
        ids = tok.encode(text, add_special_tokens=False)
        out.append({"id": p["id"], "category": p["category"], "max_tokens": p["max_tokens"], "ids": ids})
    return out


def parse_engine_out(stdout: str):
    rows = []
    cur = {}
    for line in stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            cur = {"idx": int(line.split()[2]), "parity": None}
            rows.append(cur)
        elif line.startswith("[HYBRID]") or line.startswith("[DFLASH2]") or line.startswith("[NOSPEC]"):
            m_tps = re.search(r"([\d.]+)\s+tok/s", line)
            m_acc = re.search(r"avg_accept=([\d.]+)", line)
            m_tok = re.search(r"\]\s+(\d+)\s+tokens", line)
            tag = line.split("]")[0].lstrip("[").lower()
            cur[tag] = {
                "tokens": int(m_tok.group(1)) if m_tok else 0,
                "tps": float(m_tps.group(1)) if m_tps else 0.0,
                "avg_accept": float(m_acc.group(1)) if m_acc else 1.0,
            }
        elif line.startswith("[PARITY]"):
            m = re.search(r"(\d+)/(\d+) exact match \(([^)]+)\)", line)
            if m:
                cur["parity"] = {
                    "match": int(m.group(1)),
                    "n": int(m.group(2)),
                    "verdict": m.group(3),
                }
        elif line.startswith("ALL_HYBRID_IDS:"):
            cur["out_ids"] = line.split(":", 1)[1]
    return rows


def cmd_suite16(args):
    tok = load_tok(args.tokenizer)
    items = encode_suite16(tok)
    if args.limit:
        items = items[: args.limit]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        for it in items:
            tf.write(",".join(str(x) for x in it["ids"]) + "\n")
        ids_path = tf.name
    cmd = [
        args.bin,
        "--ids-file",
        ids_path,
        "--mode",
        args.mode,
        "--max-new",
        str(args.max_new),
        "--stop-ids",
        args.stop_ids,
        "--quiet",
    ] + args.flags
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if p.returncode != 0:
        print("ENGINE FAILED:", " ".join(cmd), file=sys.stderr)
        print(p.stdout[-3000:], file=sys.stderr)
        print(p.stderr[-3000:], file=sys.stderr)
        sys.exit(p.returncode)
    rows = parse_engine_out(p.stdout)
    per = []
    tps_all, acc_all = [], []
    parity_ok, parity_n = 0, 0
    for it, r in zip(items, rows):
        tag = "hybrid" if args.mode in ("hybrid", "hybrid-both") else ("dflash2" if args.mode in ("dflash2", "both") else "nospec")
        st = r.get(tag, {})
        rec = {
            "id": it["id"],
            "category": it["category"],
            "prompt_tokens": len(it["ids"]),
            "tokens": st.get("tokens", 0),
            "tps": st.get("tps", 0.0),
            "avg_accept": st.get("avg_accept", 1.0),
        }
        if r.get("parity"):
            rec["parity"] = r["parity"]
            parity_n += 1
            if r["parity"]["verdict"].startswith("0-DIFF"):
                parity_ok += 1
            else:
                parity_ok += 0
        per.append(rec)
        if rec["tps"] > 0:
            tps_all.append(rec["tps"])
        acc_all.append(rec["avg_accept"])

    # parity count: only meaningful when both nospec+spec ran
    if parity_n:
        rec = {"parity_ok": parity_ok, "parity_n": parity_n}
    else:
        rec = {}
    summary = {
        "label": args.label,
        "mode": args.mode,
        "max_new": args.max_new,
        "flags": args.flags,
        "avg_tps": round(sum(tps_all) / max(1, len(tps_all)), 1),
        "min_tps": round(min(tps_all), 1) if tps_all else 0.0,
        "peak_tps": round(max(tps_all), 1) if tps_all else 0.0,
        "avg_accept": round(sum(acc_all) / max(1, len(acc_all)), 3),
        "parity_ok": parity_ok,
        "parity_n": parity_n,
        "wall_s": round(wall, 1),
        "cmd": cmd[:-1] + ["<ids-file>"] + args.flags,
        "prompts": per,
    }
    out = {"summary": summary, "prompts": per}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        Path(args.out + ".log").write_text(p.stdout)
        if p.stderr:
            Path(args.out + ".err.log").write_text(p.stderr)
    print(json.dumps(summary, indent=2))
    return 0


def cmd_humaneval(args):
    import eval_accuracy as ea

    ea.ENGINE_BIN = args.bin
    ea.MODEL_DIR = args.tokenizer
    tok = ea.load_tokenizer(args.tokenizer)
    stop_ids = ea.get_stop_ids(tok)
    configs = [(args.label, args.flags)]
    t0 = time.time()
    summary = ea.run_humaneval_suite(tok, stop_ids, configs, args.max_new, args.out_prefix, 164)
    wall = time.time() - t0
    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps({"wall_s": round(wall, 1), "summary": summary}, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--bin", default="/root/qwen4_fast/qwen4_fast_iq")
        p.add_argument("--tokenizer", default="/root/models/tokenizer-compat")
        p.add_argument("--label", required=True)
        p.add_argument("--extra-flags", default="")
        p.add_argument("--out", default="")

    s = sub.add_parser("suite16")
    common(s)
    s.add_argument("--mode", default="hybrid-both")
    s.add_argument("--max-new", type=int, default=256)
    s.add_argument("--stop-ids", default="248046,248044")
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(fn=cmd_suite16)

    h = sub.add_parser("humaneval")
    common(h)
    h.add_argument("--max-new", type=int, default=512)
    h.add_argument("--out-prefix", default="/root/bench/he")
    h.set_defaults(fn=cmd_humaneval)

    args = ap.parse_args()
    import shlex
    args.flags = shlex.split(args.extra_flags)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
