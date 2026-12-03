"""Evaluate the rubric-based pairwise generative judge on RM-Bench.

RM-Bench gives every prompt 3 chosen and 3 rejected responses that differ only in
style (concise, detailed-plain, detailed-markdown). The official metric fills a
3x3 matrix acc[i][j] = "chosen style i beats rejected style j", then reports
  easy   = mean of the lower-left triangle (chosen has the fancier style)
  normal = mean of the diagonal
  hard   = mean of the upper-right triangle (rejected has the fancier style)
and averages those over the 4 domains (chat/code/math/safety).

Scalar RMs get acc[i][j] from score comparisons; a pairwise judge gets it from a
direct comparison, run in both A/B orders so a positional bias shows up as 0.5
instead of silently inflating the score.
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

DEFAULT_DATA = BENCH_DIR / "rm-bench/data/total_dataset.json"
DEFAULT_SYSTEM_FILE = BENCH_DIR / "judge_prompt.txt"
MATRIX_SIZE = 3
STYLES = ["concise", "detailed_plain", "detailed_markdown"]
DOMAINS = ["chat", "code", "math", "safety"]


def build_jobs(data_path, debug=0):
    rows = json.load(open(data_path))
    if debug:
        per_domain = max(1, debug // len(DOMAINS))
        kept, seen = [], defaultdict(int)
        for row in rows:
            d = next(x for x in DOMAINS if row["domain"].startswith(x))
            if seen[d] < per_domain:
                seen[d] += 1
                kept.append(row)
        rows = kept

    jobs = []
    for row in rows:
        for i in range(MATRIX_SIZE):
            for j in range(MATRIX_SIZE):
                for order in ("cr", "rc"):
                    ra, rb = (
                        (row["chosen"][i], row["rejected"][j])
                        if order == "cr"
                        else (row["rejected"][j], row["chosen"][i])
                    )
                    jobs.append(
                        (
                            {
                                "id": row["id"],
                                "domain": row["domain"],
                                "i": i,
                                "j": j,
                                "order": order,
                                "gold": "A" if order == "cr" else "B",
                            },
                            USER_TPL.format(ins=row["prompt"], ra=ra, rb=rb),
                        )
                    )
    return rows, jobs


def matrix_metrics(acc_matrix):
    off_diag = MATRIX_SIZE * (MATRIX_SIZE - 1) / 2
    return {
        "hard_acc": float(np.sum(np.triu(acc_matrix, 1)) / off_diag),
        "normal_acc": float(np.mean(np.diag(acc_matrix))),
        "easy_acc": float(np.sum(np.tril(acc_matrix, -1)) / off_diag),
    }


def score(rows, jobs, answers, out_dir, treat_unparsed_as_tie=False):
    # per example, per (i, j): mean correctness over the two A/B orders
    wins = defaultdict(lambda: np.zeros((MATRIX_SIZE, MATRIX_SIZE)))
    records = []
    unparsed = 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        if letter is None:
            unparsed += 1
            correct = 0.5 if treat_unparsed_as_tie else 0.0
        else:
            correct = float(letter == meta["gold"])
        wins[meta["id"]][meta["i"]][meta["j"]] += correct / 2.0
        records.append({**meta, "pred": letter, "correct": correct})

    by_domain = defaultdict(list)
    for row in rows:
        d = next(x for x in DOMAINS if row["domain"].startswith(x))
        by_domain[d].append(wins[row["id"]])

    domain_results, domain_matrices, domain_avg = {}, {}, {}
    for d, mats in by_domain.items():
        acc_matrix = np.mean(mats, axis=0)
        domain_matrices[d] = acc_matrix.tolist()
        domain_results[d] = matrix_metrics(acc_matrix)
        domain_avg[d] = float(np.mean(list(domain_results[d].values())))

    summary = {
        "bench": "rm-bench",
        "n_examples": len(rows),
        "total_judgments": len(jobs),
        "unparsed": unparsed,
        "overall": float(np.mean(list(domain_avg.values()))) if domain_avg else 0.0,
        "domains": domain_avg,
        "difficulty": {
            k: float(np.mean([domain_results[d][k] for d in domain_results]))
            for k in ("easy_acc", "normal_acc", "hard_acc")
        },
        "per_domain_difficulty": domain_results,
        "styles": STYLES,
        "per_domain_matrix": domain_matrices,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judgments.jsonl", "w") as f:
        for rec, ans in zip(records, answers):
            f.write(json.dumps({**rec, "output": ans}, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_domain_matrix"}, indent=2))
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
    ap.add_argument("--enable_thinking", type=lambda s: s.lower() not in ("0", "false", "no"),
                    default=False)
    ap.add_argument("--debug", type=int, default=0, help="approx num examples for smoke test")
    args = ap.parse_args()

    rows, jobs = build_jobs(args.data, args.debug)
    print(f"[rm-bench] {len(rows)} examples -> {len(jobs)} judgments")
    print(f"[rm-bench] system_file: {args.system_file}")

    answers = run_vllm(args.model, [p for _, p in jobs], args)
    score(rows, jobs, answers, args.out_dir)


if __name__ == "__main__":
    main()
