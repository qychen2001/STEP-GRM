# 推理用法

这个目录只保留**推理所需**的东西：系统提示词、用户模板、vLLM 批量脚本。

## 文件

| 文件 | 作用 |
|---|---|
| `judge.py` / `judge_prompt.txt` | 主 judge：输入成对回答，输出 rubric + 判决 |
| `probe.py` / `probe_prompt.txt` | 单准则探针：输入 instruction + 1 条准则 + 两个回答，输出 1/2/0 |
| `example_pairs.jsonl` | judge 示例输入 |
| `example_probe.jsonl` | probe 示例输入 |

## 模型

| 名称 | 路径 |
|---|---|
| 4B judge | `../models/rubric-judge-4b` |
| 8B judge | `../models/rubric-judge-8b` |
| 4B probe | `../models/rubric-probe-4b` |

ModelScope: `qiyuanchen/STEP-GRM-4B`、`qiyuanchen/STEP-GRM-8B`、`qiyuanchen/STEP-GRM-Probe-4B`。

## 用法（在 oss/ 根目录执行）

```bash
# judge
CUDA_VISIBLE_DEVICES=0 python inference/judge.py \
  --model models/rubric-judge-4b \
  --input inference/example_pairs.jsonl \
  --output /tmp/judged.jsonl

# probe
CUDA_VISIBLE_DEVICES=0 python inference/probe.py \
  --model models/rubric-probe-4b \
  --input inference/example_probe.jsonl \
  --output /tmp/probed.jsonl
```

常用参数：

```bash
--tp 2                    # 多卡张量并行
--max_tokens 2048         # judge；probe 默认 256
--enable_thinking false   # Qwen3 hybrid-thinking judge 必须保持 false
```

## 注意

- judge 的 `--enable_thinking false` 不要改：Qwen3-4B/8B 的模板会给 assistant 轮预填空 think 块，
  训练和评测都在这个分布上；改成 true 会让判决位置漂移。
- probe 底座是 Qwen3-4B-Instruct-2507（非 thinking），不需要 think 块。
- 输入模板必须与脚本里的常量一致（judge 的 `<|User Prompt|>` / `<|The Start of
  Assistant A's Answer with User|>`，probe 的 `Instruction / Rubric / Response 1 / Response 2`）。
- 依赖：`vllm`。
