# STEP-GRM

Rubric-based pairwise generative reward model (judge). Given an instruction and two responses,
the model first writes an answer-agnostic rubric, then adjudicates each criterion
(`winner: A | B | tie`), then outputs a final `<answer>A</answer>` / `<answer>B</answer>`.

This repository contains **inference code, benchmark code, prompts, and dataset tooling**.
GitHub: https://github.com/qychen2001/STEP-GRM
Model weights and the dataset are hosted on ModelScope:

| Asset | ModelScope |
|---|---|
| STEP-GRM-4B | [`qiyuanchen/STEP-GRM-4B`](https://modelscope.cn/models/qiyuanchen/STEP-GRM-4B) |
| STEP-GRM-8B | [`qiyuanchen/STEP-GRM-8B`](https://modelscope.cn/models/qiyuanchen/STEP-GRM-8B) |
| STEP-GRM-Probe-4B | [`qiyuanchen/STEP-GRM-Probe-4B`](https://modelscope.cn/models/qiyuanchen/STEP-GRM-Probe-4B) |
| Dataset | [`qiyuanchen/STEP-GRM-Dataset`](https://modelscope.cn/datasets/qiyuanchen/STEP-GRM-Dataset) |

Training code is intentionally not included. The frozen criterion-level probe is used as a
reward during reinforcement learning and is **not needed for judge inference**.

## Layout

```
.
├── inference/
│   ├── judge.py                 # minimal vLLM batch inference for the judge
│   ├── judge_prompt.txt         # judge system prompt
│   ├── probe.py                 # minimal vLLM inference for the probe
│   ├── probe_prompt.txt         # criterion-level probe system prompt
│   ├── example_pairs.jsonl
│   └── example_probe.jsonl
├── benchmarks/
│   ├── rewardbench.py           # RewardBench v1/v2 (+ shared run_vllm)
│   ├── judgebench.py            # JudgeBench
│   ├── helpsteer3.py            # HelpSteer3 preference
│   ├── rmbench.py               # RM-Bench
│   ├── ifpairs.py               # IFPairs
│   ├── combine_shards.py
│   └── judge_prompt.txt
└── run_benchmarks.sh            # full benchmark battery
```

The local release bundle (not tracked by git) keeps the weights and dataset under `models/` and
`dataset/`; the public copies live on ModelScope.

## Quick start

Input: one JSON object per line.

```json
{"id":"0","instruction":"...","response_a":"...","response_b":"...","label":"A"}
```

```bash
CUDA_VISIBLE_DEVICES=0 python inference/judge.py \
  --model models/rubric-judge-4b \
  --input inference/example_pairs.jsonl \
  --output /tmp/judged.jsonl
```

Output adds `verdict` (`A` / `B` / `null`) and the full `judge_output`.

Probe (optional, only for reproducing the reinforcement-learning reward):

```bash
CUDA_VISIBLE_DEVICES=0 python inference/probe.py \
  --model models/rubric-probe-4b \
  --input inference/example_probe.jsonl \
  --output /tmp/probed.jsonl
```

Important:
- Keep `--enable_thinking false`. The Qwen3 hybrid-thinking template pre-fills an empty think
  block; training and benchmarking both use that distribution.
- The user template (`<|User Prompt|>` / `<|The Start of Assistant A's Answer with User|>` ...)
  is built into `inference/judge.py` and must match `benchmarks/rewardbench.py`.

## Models

| Name | Base | Training | Checkpoint |
|---|---|---|---|
| `STEP-GRM-4B` | Qwen3-4B | supervised fine-tuning (full) → reinforcement learning (GRPO) 500 steps | final step 500 |
| `STEP-GRM-8B` | Qwen3-8B | supervised fine-tuning (full) → reinforcement learning (GRPO) 500 steps | final step 500 |
| `STEP-GRM-Probe-4B` | Qwen3-4B-Instruct-2507 | supervised fine-tuning on 402,704 criteria | final epoch |

### Benchmark results

Greedy decoding, `enable_thinking=false`, release prompt, both A/B orders (position-debiased).

| Benchmark | 4B | 8B |
|---|---:|---:|
| JudgeBench | 0.6049 | 0.6393 |
| HelpSteer3 | 0.7497 | 0.7703 |
| RM-Bench | 0.7397 | 0.7568 |
| RewardBench v1 | 0.8525 | 0.8716 |
| RewardBench v2 (macro) | 0.7011 | 0.7134 |
| PPE-Human | 0.6278 | 0.6400 |
| RMB Pairwise | 0.7256 | 0.7409 |

## Dataset

`qiyuanchen/STEP-GRM-Dataset` holds the full, unsplit judge dataset:

- `dataset.jsonl` — 106,527 pairs;
- `dataset.meta.jsonl` — `uid`, `source`, `label`.

Sources: skywork (52,824), helpsteer3 (35,438), math_step_dpo (10,526),
code_pref_pairs (7,739). See the dataset card on ModelScope for schema and licensing notes.

## Benchmarks

The scripts are self-relative and expect benchmark data in this layout:

```
.
├── data/
│   ├── JudgeBench/data/{gpt,claude}-00000-of-00001.jsonl
│   ├── HelpSteer3/preference/validation.jsonl.gz
│   └── IFPairs/...
└── benchmarks/
    ├── reward-bench/data/reward-bench/data/filtered-00000-of-00001.parquet
    ├── reward-bench/data/reward-bench-2/data/test-00000-of-00001.parquet
    └── rm-bench/data/total_dataset.json
```

Benchmark corpora are not bundled (third-party licenses). Download them from their original
repositories and place them as above.

```bash
# full battery
bash run_benchmarks.sh

# subset
MODELS="judge_4b:models/rubric-judge-4b" BENCHES="judgebench v1" bash run_benchmarks.sh
```

Results are written to `output/benchmarks/<bench>/<model>/summary.json`.

## License

Code and model weights: Apache-2.0 (model weights inherit Qwen3's license).
Dataset: see the dataset card on ModelScope; upstream preference data keeps its own license.
