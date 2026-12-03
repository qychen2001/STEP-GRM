#!/usr/bin/env python3
"""Minimal inference for the rubric-based pairwise judge.

Input : JSONL, one object per line:
        {"id": "...", "instruction": "...", "response_a": "...", "response_b": "...",
         "label": "A"|"B"}          # label optional, only used to print accuracy
Output: JSONL with the full judge completion and the parsed verdict.

Example:
    CUDA_VISIBLE_DEVICES=0 python inference/judge.py \
        --model models/rubric-judge-4b \
        --input pairs.jsonl --output judged.jsonl \
        --system_file inference/judge_prompt.txt

The model is a Qwen3 hybrid-thinking checkpoint trained with the empty think block
pre-filled, so `--enable_thinking false` must stay set at inference (same as training
and the benchmark scripts).
"""

import argparse
import json
import re
from pathlib import Path

ANSWER_RE = re.compile(r"<answer>\s*([AB])\s*</answer>", re.IGNORECASE)

# Judge user turn -- must match benchmarks/rewardbench.py USER_TPL exactly,
# otherwise the prompt distribution differs from training.
USER_TPL = (
    "<|User Prompt|>\n{ins}\n\n"
    "<|The Start of Assistant A's Answer with User|>\n{ra}\n"
    "<|The End of Assistant A's Answer with User|>\n\n"
    "<|The Start of Assistant B's Answer with User|>\n{rb}\n"
    "<|The End of Assistant B's Answer with User|>"
)


def parse_answer(text: str):
    matches = ANSWER_RE.findall(text)
    if matches:
        return matches[-1].upper()
    partial = re.findall(r"<answer>\s*([AB])", text, re.IGNORECASE)
    return partial[-1].upper() if partial else None


def load_pairs(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--input", required=True, help="input JSONL")
    ap.add_argument("--output", required=True, help="output JSONL")
    ap.add_argument("--system_file", default=str(Path(__file__).with_name("judge_prompt.txt")))
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=40960)
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--enable_thinking", choices=["true", "false"], default="false")
    args = ap.parse_args()

    rows = load_pairs(Path(args.input))
    system_prompt = Path(args.system_file).read_text()

    messages = [
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": USER_TPL.format(
                    ins=r["instruction"], ra=r["response_a"], rb=r["response_b"]
                ),
            },
        ]
        for r in rows
    ]

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        gpu_memory_utilization=args.gpu_util,
        max_model_len=args.max_model_len,
        enforce_eager=False,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outs = llm.chat(
        messages,
        sampling,
        chat_template_kwargs={"enable_thinking": args.enable_thinking == "true"},
    )

    n_correct = n_labeled = n_unparsed = 0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row, out in zip(rows, outs):
            text = out.outputs[0].text
            verdict = parse_answer(text)
            if verdict is None:
                n_unparsed += 1
            rec = {**row, "verdict": verdict, "judge_output": text}
            label = row.get("label")
            if label in ("A", "B"):
                n_labeled += 1
                n_correct += int(verdict == label)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[judge] wrote {len(rows)} rows -> {out_path}")
    print(f"[judge] unparsed={n_unparsed}")
    if n_labeled:
        print(f"[judge] accuracy={n_correct / n_labeled:.4f} ({n_correct}/{n_labeled})")


if __name__ == "__main__":
    main()
