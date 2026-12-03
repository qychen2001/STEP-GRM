"""Evaluate the rubric-based pairwise generative judge on JudgeBench.

JudgeBench (ScalerLab/JudgeBench) has objective per-pair labels ("A>B"/"B>A")
over 620 response pairs (gpt split: 350, claude split: 270) drawn from
mmlu-pro / livebench / livecodebench. Following the official protocol, every
pair is judged in both A/B orders so positional bias cancels out; a pair's
credit is the mean correctness over the two orders.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from rewardbench import USER_TPL, parse_answer, run_vllm  # noqa: E402

DEFAULT_DATA = BENCH_DIR.parent / "data/JudgeBench/data"
DEFAULT_SYSTEM_FILE = BENCH_DIR / "judge_prompt.txt"
SPLITS = {
    "gpt": "gpt-00000-of-00001.jsonl",
    "claude": "claude-00000-of-00001.jsonl",
}


def load_split(data_dir, split, debug=0):
    path = Path(data_dir) / SPLITS[split]
    rows = [json.loads(l) for l in open(path)]
    if debug:
        rows = rows[:debug]
    return rows


def build_jobs(rows):
    jobs = []
    for row in rows:
        gold_winner = "A" if row["label"] == "A>B" else "B"
        for order in ("ab", "ba"):
            ra, rb = (
                (row["response_A"], row["response_B"])
                if order == "ab"
                else (row["response_B"], row["response_A"])
            )
            # gold letter in the presented order
            gold = gold_winner if order == "ab" else ("B" if gold_winner == "A" else "A")
            jobs.append(
                (
                    {
                        "pair_id": row["pair_id"],
                        "source": row["source"],
                        "split": row["response_model"],
                        "order": order,
                        "gold": gold,
                    },
                    USER_TPL.format(ins=row["question"], ra=ra, rb=rb),
                )
            )
    return jobs


def domain_of(source):
    return source.split("-")[0]


def score(rows, jobs, answers, out_dir, split_name):
    wins = defaultdict(float)  # pair_id -> credit in [0, 1]
    records = []
    unparsed = 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        if letter is None:
            unparsed += 1
            correct = 0.5  # tie
        else:
            correct = float(letter == meta["gold"])
        wins[meta["pair_id"]] += correct / 2.0
        records.append({**meta, "pred": letter, "correct": correct})

    src2row = {r["pair_id"]: r for r in rows}
    by_domain, by_source = defaultdict(list), defaultdict(list)
    for pid, credit in wins.items():
        src = src2row[pid]["source"]
        by_source[src].append(credit)
        by_domain[domain_of(src)].append(credit)

    summary = {
        "bench": "judgebench",
        "split": split_name,
        "n_examples": len(rows),
        "total_judgments": len(jobs),
        "unparsed": unparsed,
        "overall": float(np.mean(list(wins.values()))),
        "domains": {k: float(np.mean(v)) for k, v in sorted(by_domain.items())},
        "sources": {k: float(np.mean(v)) for k, v in sorted(by_source.items())},
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judgments.jsonl", "w") as f:
        for rec, ans in zip(records, answers):
            f.write(json.dumps({**rec, "output": ans}, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--split", choices=["gpt", "claude", "both"], default="both")
    ap.add_argument("--system_file", default=str(DEFAULT_SYSTEM_FILE))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--debug", type=int, default=0, help="num pairs for smoke test")
    ap.add_argument("--enable_thinking", type=lambda s: s.lower() not in ("0", "false", "no"),
                    default=False)
    args = ap.parse_args()

    splits = ["gpt", "claude"] if args.split == "both" else [args.split]
    summaries = {}
    for s in splits:
        rows = load_split(args.data, s, args.debug)
        jobs = build_jobs(rows)
        print(f"[judgebench/{s}] {len(rows)} pairs -> {len(jobs)} judgments")
        answers = run_vllm(args.model, [p for _, p in jobs], args)
        out = Path(args.out_dir) / s if len(splits) > 1 else args.out_dir
        summaries[s] = score(rows, jobs, answers, out, s)

    if len(summaries) > 1:
        overall = float(np.mean([m["overall"] for m in summaries.values()]))
        merged = {
            "bench": "judgebench",
            "overall": overall,
            "splits": {s: m["overall"] for s, m in summaries.items()},
            "domains": {
                k: float(np.mean([m["domains"][k] for m in summaries.values() if k in m["domains"]]))
                for k in sorted({d for m in summaries.values() for d in m["domains"]})
            },
        }
        out_base = Path(args.out_dir)
        out_base.mkdir(parents=True, exist_ok=True)
        with open(out_base / "summary.json", "w") as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
        print(json.dumps(merged, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
