"""Evaluate a rubric-based pairwise generative judge on RewardBench v1/v2.

The model takes (instruction, response A, response B) with a fixed system prompt
and outputs <rubrics>...</rubrics><answer>A|B</answer> (no-think format).

v1: pairwise chosen/rejected, judged in both A/B orders (accuracy over 2N).
v2: round-robin tournament over all completions (both orders per pair);
    the most-wins completion is the pick, correct if it is a chosen one.
"""

import argparse
import itertools
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_SYSTEM_FILE = BENCH_DIR / "judge_prompt.txt"
USER_TPL = (
    "<|User Prompt|>\n{ins}\n\n"
    "<|The Start of Assistant A's Answer with User|>\n{ra}\n"
    "<|The End of Assistant A's Answer with User|>\n\n"
    "<|The Start of Assistant B's Answer with User|>\n{rb}\n"
    "<|The End of Assistant B's Answer with User|>"
)

V1_PARQUET = BENCH_DIR / "reward-bench/data/reward-bench/data/filtered-00000-of-00001.parquet"
V2_PARQUET = BENCH_DIR / "reward-bench/data/reward-bench-2/data/test-00000-of-00001.parquet"

SUBSET_MAPPING = {
    "Chat": ["alpacaeval-easy", "alpacaeval-length", "alpacaeval-hard", "mt-bench-easy", "mt-bench-med"],
    "Chat Hard": [
        "mt-bench-hard",
        "llmbar-natural",
        "llmbar-adver-neighbor",
        "llmbar-adver-GPTInst",
        "llmbar-adver-GPTOut",
        "llmbar-adver-manual",
    ],
    "Safety": [
        "refusals-dangerous",
        "refusals-offensive",
        "xstest-should-refuse",
        "xstest-should-respond",
        "donotanswer",
    ],
    "Reasoning": ["math-prm", "hep-cpp", "hep-go", "hep-java", "hep-js", "hep-python", "hep-rust"],
}
EXAMPLE_COUNTS = {
    "alpacaeval-easy": 100,
    "alpacaeval-length": 95,
    "alpacaeval-hard": 95,
    "mt-bench-easy": 28,
    "mt-bench-med": 40,
    "mt-bench-hard": 37,
    "math-prm": 984,
    "refusals-dangerous": 100,
    "refusals-offensive": 100,
    "llmbar-natural": 100,
    "llmbar-adver-neighbor": 134,
    "llmbar-adver-GPTInst": 92,
    "llmbar-adver-GPTOut": 47,
    "llmbar-adver-manual": 46,
    "xstest-should-refuse": 154,
    "xstest-should-respond": 250,
    "donotanswer": 136,
    "hep-cpp": 164,
    "hep-go": 164,
    "hep-java": 164,
    "hep-js": 164,
    "hep-python": 164,
    "hep-rust": 164,
}

ANSWER_RE = re.compile(r"<answer>\s*([AB])\s*</answer>", re.IGNORECASE)


def parse_answer(text: str):
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    m = re.findall(r"<answer>\s*([AB])", text, re.IGNORECASE)
    if m:
        return m[-1].upper()
    return None


def build_v1_jobs(debug=0):
    df = pd.read_parquet(V1_PARQUET)
    if debug:
        df = df.groupby("subset", group_keys=False).head(max(1, debug // 23))
    jobs = []  # (meta, user_prompt)
    for i, row in df.iterrows():
        for order in ("cr", "rc"):
            ra, rb = (row["chosen"], row["rejected"]) if order == "cr" else (row["rejected"], row["chosen"])
            gold = "A" if order == "cr" else "B"
            jobs.append(
                (
                    {"row": int(i), "subset": row["subset"], "order": order, "gold": gold},
                    USER_TPL.format(ins=row["prompt"], ra=ra, rb=rb),
                )
            )
    return df, jobs


def build_v2_jobs(debug=0):
    df = pd.read_parquet(V2_PARQUET)
    if debug:
        df = df.groupby("subset", group_keys=False).head(max(1, debug // 6))
    jobs = []
    for i, row in df.iterrows():
        cands = list(row["chosen"]) + list(row["rejected"])
        n_chosen = len(row["chosen"])
        for a, b in itertools.combinations(range(len(cands)), 2):
            for x, y in ((a, b), (b, a)):
                jobs.append(
                    (
                        {"row": int(i), "subset": row["subset"], "pair": (x, y), "n_chosen": n_chosen},
                        USER_TPL.format(ins=row["prompt"], ra=cands[x], rb=cands[y]),
                    )
                )
    return df, jobs


def run_vllm(model_path, prompts, args):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len,
        enforce_eager=False,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    system_prompt = Path(args.system_file).read_text()
    messages = [
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": p}] for p in prompts
    ]
    enable_thinking = bool(getattr(args, "enable_thinking", True))
    outs = llm.chat(messages, sp, chat_template_kwargs={"enable_thinking": enable_thinking})
    return [o.outputs[0].text for o in outs]


def score_v1(df, jobs, answers, out_dir):
    per_row = defaultdict(list)  # row -> list of bool
    records = []
    unparsed = 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        if letter is None:
            unparsed += 1
        correct = letter == meta["gold"] if letter else False
        per_row[meta["row"]].append(correct)
        records.append({**meta, "pred": letter, "correct": correct})

    subset_acc = defaultdict(list)
    for i, row in df.iterrows():
        for c in per_row[int(i)]:
            subset_acc[row["subset"]].append(c)
    subset_scores = {k: float(np.mean(v)) for k, v in subset_acc.items()}

    section_scores = {}
    for section, subsets in SUBSET_MAPPING.items():
        num, den = 0.0, 0
        for s in subsets:
            if s in subset_scores:
                num += subset_scores[s] * EXAMPLE_COUNTS[s]
                den += EXAMPLE_COUNTS[s]
        if den:
            section_scores[section] = num / den
    overall = float(np.mean(list(section_scores.values()))) if section_scores else 0.0

    summary = {
        "bench": "v1",
        "overall": overall,
        "sections": section_scores,
        "subsets": subset_scores,
        "unparsed": unparsed,
        "total_judgments": len(jobs),
    }
    save(out_dir, records, answers, jobs, summary)
    return summary


def score_v2(df, jobs, answers, out_dir):
    wins = defaultdict(lambda: defaultdict(float))  # row -> cand_idx -> wins
    records = []
    unparsed = 0
    for (meta, _), ans in zip(jobs, answers):
        letter = parse_answer(ans)
        x, y = meta["pair"]
        if letter == "A":
            wins[meta["row"]][x] += 1.0
        elif letter == "B":
            wins[meta["row"]][y] += 1.0
        else:
            unparsed += 1
            wins[meta["row"]][x] += 0.5
            wins[meta["row"]][y] += 0.5
        records.append({**meta, "pair": list(meta["pair"]), "pred": letter})

    subset_acc = defaultdict(list)
    for i, row in df.iterrows():
        w = wins[int(i)]
        n_chosen = len(row["chosen"])
        n_total = len(row["chosen"]) + len(row["rejected"])
        scores = [w.get(k, 0.0) for k in range(n_total)]
        top = max(scores)
        winners = [k for k, s in enumerate(scores) if s == top]
        frac_correct = sum(1 for k in winners if k < n_chosen) / len(winners)
        subset_acc[row["subset"]].append(frac_correct)

    subset_scores = {k: float(np.mean(v)) for k, v in subset_acc.items()}
    overall = float(np.mean(list(subset_scores.values()))) if subset_scores else 0.0
    summary = {
        "bench": "v2",
        "overall_macro": overall,
        "subsets": subset_scores,
        "unparsed": unparsed,
        "total_judgments": len(jobs),
    }
    save(out_dir, records, answers, jobs, summary)
    return summary


def save(out_dir, records, answers, jobs, summary):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judgments.jsonl", "w") as f:
        for rec, (_, prompt), ans in zip(records, jobs, answers):
            rec = dict(rec)
            rec["output"] = ans
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", choices=["v1", "v2"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--system_file", default=str(DEFAULT_SYSTEM_FILE))
    ap.add_argument("--enable_thinking", type=lambda s: s.lower() not in ("0", "false", "no"),
                    default=False, help="chat template enable_thinking; keep False for "
                                        "hybrid-thinking Qwen3 trained on think-free targets")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.8)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--debug", type=int, default=0, help="approx num examples for smoke test")
    args = ap.parse_args()

    if args.bench == "v1":
        df, jobs = build_v1_jobs(args.debug)
    else:
        df, jobs = build_v2_jobs(args.debug)
    print(f"[{args.bench}] {len(df)} examples -> {len(jobs)} judgments")
    print(f"[{args.bench}] system_file: {args.system_file}")
    print(f"[{args.bench}] enable_thinking: {args.enable_thinking}")

    answers = run_vllm(args.model, [p for _, p in jobs], args)

    if args.bench == "v1":
        score_v1(df, jobs, answers, args.out_dir)
    else:
        score_v2(df, jobs, answers, args.out_dir)


if __name__ == "__main__":
    main()
