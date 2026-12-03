#!/usr/bin/env python3
"""Minimal inference for the frozen single-criterion probe.

The probe reads (instruction, one rubric criterion, response_1, response_2) and answers
`<answer>1</answer>` (criterion favors response 1), `<answer>2</answer>` or
`<answer>0</answer>` (tie / no separation). It is the per-criterion reward model used
during RL training; it is NOT required to run the judge.

Input JSONL:
    {"id":"0","instruction":"...","criterion":"...","response_1":"...","response_2":"...",
     "label":"1"|"2"|"0"}      # label optional, only for accuracy
Output JSONL adds `verdict` and the raw `probe_output`.

Example:
    CUDA_VISIBLE_DEVICES=0 python inference/probe.py \
        --model models/rubric-probe-4b \
        --input inference/example_probe.jsonl --output /tmp/probe.jsonl
"""

import argparse
import json
import re
from pathlib import Path

ANSWER_RE = re.compile(r"<answer>\s*([012])\s*</answer>", re.IGNORECASE)

USER_TPL = (
    "Instruction:\n{ins}\n\n"
    "Rubric:\n1. {criterion}\n\n"
    "Response 1:\n{r1}\n\n"
    "Response 2:\n{r2}\n\n"
    "Which response do these criteria favor? Answer with only <answer>1</answer>, "
    "<answer>2</answer>, or <answer>0</answer> if the criteria do not separate them."
)


def parse_answer(text: str):
    m = ANSWER_RE.findall(text)
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--system_file", default=str(Path(__file__).with_name("probe_prompt.txt")))
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=16384)
    ap.add_argument("--max_tokens", type=int, default=256)
    args = ap.parse_args()

    rows = [json.loads(line) for line in Path(args.input).read_text().splitlines() if line.strip()]
    system_prompt = Path(args.system_file).read_text()
    messages = [
        [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": USER_TPL.format(
                    ins=r["instruction"],
                    criterion=r["criterion"],
                    r1=r["response_1"],
                    r2=r["response_2"],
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
    outs = llm.chat(messages, SamplingParams(temperature=0.0, max_tokens=args.max_tokens))

    n_correct = n_labeled = n_unparsed = 0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row, out in zip(rows, outs):
            text = out.outputs[0].text
            verdict = parse_answer(text)
            if verdict is None:
                n_unparsed += 1
            label = str(row.get("label"))
            if label in ("0", "1", "2"):
                n_labeled += 1
                n_correct += int(verdict == label)
            f.write(json.dumps({**row, "verdict": verdict, "probe_output": text},
                               ensure_ascii=False) + "\n")

    print(f"[probe] wrote {len(rows)} rows -> {out_path}")
    print(f"[probe] unparsed={n_unparsed}")
    if n_labeled:
        print(f"[probe] accuracy={n_correct / n_labeled:.4f} ({n_correct}/{n_labeled})")


if __name__ == "__main__":
    main()
