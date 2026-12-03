"""Evaluate the rubric-based pairwise generative judge on HelpSteer3-Preference.

The validation split has 2017 human-labeled pairs with ``overall_preference`` in
[-3, 3] (negative = response1 better). Ties (preference == 0, 97 pairs) are
dropped because the judge only emits A/B, leaving 1920 pairs. Every pair is
judged in both A/B orders so positional bias cancels out; a pair's credit is the
mean correctness over the two orders.

Accuracy is broken down by domain (general/code/multilingual/stem) and by
preference strength (|overall_preference| = 1/2/3, i.e. slightly/better/much
better), which is the difficulty axis of this benchmark.
"""

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from rewardbench import USER_TPL, parse_answer, run_vllm  # noqa: E402

DEFAULT_DATA = BENCH_DIR.parent / "data/HelpSteer3/preference/validation.jsonl.gz"
DEFAULT_SYSTEM_FILE = BENCH_DIR / "judge_prompt.txt"


def load_rows(path, debug=0):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        rows = [json.loads(l) for l in f]
    rows = [r for r in rows if r["overall_preference"] != 0]
    if debug:
        rows = rows[:debug]
    return rows


def render_context(context):
    """Flatten the multi-turn context into a single instruction string."""
    if len(context) == 1:
        return context[0]["content"]
    parts = []
    for m in context:
        speaker = "User" if m["role"] == "user" else "Assistant"
        parts.append(f"{speaker}: {m['content']}")
    return "\n\n".join(parts)


def build_jobs(rows):
    jobs = []
    for i, row in enumerate(rows):
        pref = row["overall_preference"]
        gold_winner = "A" if pref < 0 else "B"  # A == response1
        ins = render_context(row["context"])
        for order in ("ab", "ba"):
            ra, rb = (
                (row["response1"], row["response2"])
                if order == "ab"
                else (row["response2"], row["response1"])
            )
            gold = gold_winner if order == "ab" else ("B" if gold_winner == "A" else "A")
            jobs.append(
                (
                    {
                        "pair_id": i,
                        "domain": row["domain"],
                        "language": row["language"],
                        "strength": abs(pref),
                        "order": order,
                        "gold": gold,
                    },
                    USER_TPL.format(ins=ins, ra=ra, rb=rb),
                )
            )
    return jobs


def score(rows, jobs, answers, out_dir):
    credit = defaultdict(float)  # pair_id -> credit in [0, 1]
    preds = defaultdict(dict)  # pair_id -> order -> letter
    records = []
    unparsed = 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        if letter is None:
            unparsed += 1
            correct = 0.5
        else:
            correct = float(letter == meta["gold"])
        credit[meta["pair_id"]] += correct / 2.0
        preds[meta["pair_id"]][meta["order"]] = letter
        records.append({**meta, "pred": letter, "correct": correct})

    by_domain, by_strength, by_language = defaultdict(list), defaultdict(list), defaultdict(list)
    for pid, c in credit.items():
        meta = rows[pid]
        by_domain[meta["domain"]].append(c)
        by_strength[abs(meta["overall_preference"])].append(c)
        by_language[meta["language"]].append(c)

    # a pair is position-consistent when the two orders name the same response
    consistent = []
    for pid, p in preds.items():
        ab, ba = p.get("ab"), p.get("ba")
        if ab is None or ba is None:
            consistent.append(0.0)
        else:
            consistent.append(float(ab != ba))  # flipped letter == same response

    summary = {
        "bench": "helpsteer3-preference",
        "split": "validation",
        "n_examples": len(rows),
        "total_judgments": len(jobs),
        "unparsed": unparsed,
        "overall": float(np.mean(list(credit.values()))),
        "position_consistency": float(np.mean(consistent)),
        "domains": {k: float(np.mean(v)) for k, v in sorted(by_domain.items())},
        "domain_counts": {k: len(v) for k, v in sorted(by_domain.items())},
        "strength": {str(k): float(np.mean(v)) for k, v in sorted(by_strength.items())},
        "strength_counts": {str(k): len(v) for k, v in sorted(by_strength.items())},
        "languages": {
            k: float(np.mean(v)) for k, v in sorted(by_language.items()) if len(v) >= 20
        },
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
    ap.add_argument("--system_file", default=str(DEFAULT_SYSTEM_FILE))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--debug", type=int, default=0, help="num pairs for smoke test")
    ap.add_argument("--enable_thinking", type=lambda s: s.lower() not in ("0", "false", "no"),
                    default=False)
    args = ap.parse_args()

    rows = load_rows(args.data, args.debug)
    jobs = build_jobs(rows)
    print(f"[helpsteer3] {len(rows)} non-tie pairs -> {len(jobs)} judgments")
    print(f"[helpsteer3] system_file: {args.system_file}")

    answers = run_vllm(args.model, [p for _, p in jobs], args)
    score(rows, jobs, answers, args.out_dir)


if __name__ == "__main__":
    main()
