"""Evaluate the rubric-based pairwise judge on the FollowBench / InfoBench /
IFBench / PPE-IFEval pairs.

Input is pairs.jsonl (from build_if_pairs.py or prep_ppe_pairs.py): chosen
satisfies every constraint of the instruction, rejected violates at least one,
and both come from the same generator model.

Position matters here. Every pair stores chosen first, so presenting chosen as
Response A ("ab" order) puts the gold answer on the A side for *every* pair --
accuracy in that order alone is just the judge's A-rate, and a judge that always
answers A would score 100. Two modes avoid that trap:

  --sides random : each pair gets a seeded side, so one judgment per pair and the
                   number is directly interpretable (always-A scores ~50)
  --sides both   : judge both orders and average per pair (default). Same
                   expectation as random sides but lower variance, which matters
                   for the small sets (FollowBench 166 pairs, IFBench 107).

`single_random` in the summary is the random-side estimate; with --sides both it
is simulated by drawing one of the two stored orders per pair. `chosen_at_A` is
the raw ab-order accuracy, reported only as a position-bias diagnostic.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH_DIR))

from rewardbench import USER_TPL, parse_answer, run_vllm  # noqa: E402

DEFAULT_SYSTEM_FILE = BENCH_DIR / "judge_prompt.txt"
GROUP_KEYS = ("category", "level", "subset", "n_constraints")


def load_pairs(path, debug=0):
    pairs = [json.loads(l) for l in open(path)]
    if debug:
        pairs = pairs[:debug]
    return pairs


def build_jobs(pairs, sides="both", seed=42):
    rng = random.Random(seed)
    jobs = []
    for i, p in enumerate(pairs):
        orders = ("ab", "ba") if sides == "both" else (rng.choice(("ab", "ba")),)
        for order in orders:
            ra, rb = (p["chosen"], p["rejected"]) if order == "ab" else (p["rejected"], p["chosen"])
            gold = "A" if order == "ab" else "B"
            jobs.append(
                (
                    {"idx": i, "pid": p["pid"], "order": order, "gold": gold},
                    USER_TPL.format(ins=p["instruction"], ra=ra, rb=rb),
                )
            )
    return jobs


def score(pairs, jobs, answers, out_dir, bench, seed=42):
    credit = defaultdict(list)
    per_order = defaultdict(dict)
    preds = defaultdict(dict)
    records, unparsed = [], 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        if letter is None:
            unparsed += 1
            correct = 0.5
        else:
            correct = float(letter == meta["gold"])
        credit[meta["idx"]].append(correct)
        per_order[meta["order"]][meta["idx"]] = correct
        preds[meta["idx"]][meta["order"]] = letter
        records.append({**meta, "pred": letter, "correct": correct})

    pair_credit = {idx: float(np.mean(v)) for idx, v in credit.items()}

    # random-side single pass: one judgment per pair, side drawn with a fixed seed
    rng = random.Random(seed)
    single = []
    for idx in sorted(pair_credit):
        got = preds[idx]
        order = rng.choice(("ab", "ba")) if len(got) > 1 else next(iter(got))
        single.append(per_order[order][idx])

    groups = defaultdict(lambda: defaultdict(list))
    for idx, c in pair_credit.items():
        for key in GROUP_KEYS:
            if key in pairs[idx]["meta"]:
                groups[key][pairs[idx]["meta"][key]].append(c)
    by_violated = defaultdict(list)
    for idx, c in pair_credit.items():
        by_violated[pairs[idx]["n_violated"]].append(c)

    consistent = [float(p["ab"] != p["ba"]) for p in preds.values() if len(p) > 1 and None not in p.values()]

    summary = {
        "bench": bench,
        "n_pairs": len(pairs),
        "total_judgments": len(jobs),
        "unparsed": unparsed,
        "overall": float(np.mean(list(pair_credit.values()))),
        "single_random": float(np.mean(single)),
        "pred_a_rate": {
            order: float(np.mean([preds[i].get(order) == "A" for i in per_order[order]]))
            for order in sorted(per_order)
        },
        "n_violated": {str(k): float(np.mean(v)) for k, v in sorted(by_violated.items())},
        "n_violated_counts": {str(k): len(v) for k, v in sorted(by_violated.items())},
    }
    if "ab" in per_order:
        summary["chosen_at_A"] = float(np.mean(list(per_order["ab"].values())))
    if consistent:
        summary["position_consistency"] = float(np.mean(consistent))
    for key, buckets in groups.items():
        summary[key] = {str(k): float(np.mean(v)) for k, v in sorted(buckets.items())}
        summary[f"{key}_counts"] = {str(k): len(v) for k, v in sorted(buckets.items())}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judgments.jsonl", "w") as f:
        for rec, ans in zip(records, answers):
            f.write(json.dumps({**rec, "output": ans}, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def rescore(args):
    pairs = load_pairs(args.pairs, args.debug)
    recs = [json.loads(l) for l in open(Path(args.out_dir) / "judgments.jsonl")]
    jobs = [({k: r[k] for k in ("idx", "pid", "order", "gold")}, None) for r in recs]
    answers = [r["output"] for r in recs]
    print(f"[{args.bench}] rescoring {len(recs)} stored judgments over {len(pairs)} pairs")
    score(pairs, jobs, answers, args.out_dir, args.bench, args.seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="not needed with --rescore")
    ap.add_argument("--pairs", required=True, help="pairs.jsonl from build_if_pairs.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--bench", default="if-pairs")
    ap.add_argument("--sides", choices=["both", "random"], default="both")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="recompute the summary from a finished run's judgments.jsonl, no model needed",
    )
    ap.add_argument("--system_file", default=str(DEFAULT_SYSTEM_FILE))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--debug", type=int, default=0, help="num pairs for smoke test")
    ap.add_argument("--enable_thinking", type=lambda s: s.lower() not in ("0", "false", "no"),
                    default=False)
    args = ap.parse_args()

    if args.rescore:
        rescore(args)
        return
    if not args.model:
        ap.error("--model is required unless --rescore is given")

    pairs = load_pairs(args.pairs, args.debug)
    jobs = build_jobs(pairs, args.sides, args.seed)
    print(f"[{args.bench}] {len(pairs)} pairs -> {len(jobs)} judgments (sides={args.sides})")

    answers = run_vllm(args.model, [p for _, p in jobs], args)
    score(pairs, jobs, answers, args.out_dir, args.bench, args.seed)


if __name__ == "__main__":
    main()
