"""Combine per-shard ifpairs.py summaries into one exact aggregate.

Sharding splits pairs.jsonl into disjoint contiguous shards; each shard's
summary.json reports means over its own pairs. Because `overall`,
`single_random`, `chosen_at_A` and `pred_a_rate` are per-pair means, the global
value is the n_pairs-weighted mean of the shard values (exact). Group breakdowns
(category/subset/...) are combined with their `<key>_counts` weights (exact).
`unparsed`/`total_judgments`/`n_pairs` are summed. `position_consistency` is
n_pairs-weighted (a hair approximate: shards with unparsed orders drop those
pairs from the consistency denominator).

Usage: python benchmarks/combine_shards.py <tag_dir>   # tag_dir/shard_*/summary.json
Writes <tag_dir>/summary.json.
"""

import glob
import json
import sys
from pathlib import Path


def main():
    tag_dir = Path(sys.argv[1])
    shard_files = sorted(glob.glob(str(tag_dir / "shard_*" / "summary.json")))
    if not shard_files:
        print(f"no shard summaries under {tag_dir}", file=sys.stderr)
        sys.exit(1)
    S = [json.load(open(f)) for f in shard_files]
    N = [d["n_pairs"] for d in S]

    def wmean(key):
        num = den = 0.0
        for d, n in zip(S, N):
            if key in d and d[key] is not None:
                num += d[key] * n
                den += n
        return (num / den) if den else None

    out = {
        "bench": S[0].get("bench"),
        "n_pairs": sum(N),
        "total_judgments": sum(d["total_judgments"] for d in S),
        "unparsed": sum(d["unparsed"] for d in S),
        "overall": wmean("overall"),
        "single_random": wmean("single_random"),
        "n_shards": len(S),
    }
    for k in ("chosen_at_A", "position_consistency"):
        v = wmean(k)
        if v is not None:
            out[k] = v

    orders = set()
    for d in S:
        orders |= set(d.get("pred_a_rate", {}))
    out["pred_a_rate"] = {}
    for o in sorted(orders):
        num = den = 0.0
        for d, n in zip(S, N):
            if o in d.get("pred_a_rate", {}):
                num += d["pred_a_rate"][o] * n
                den += n
        out["pred_a_rate"][o] = (num / den) if den else None

    group_keys = set()
    for d in S:
        for k in d:
            if k.endswith("_counts"):
                group_keys.add(k[: -len("_counts")])
    for gk in sorted(group_keys):
        ck = f"{gk}_counts"
        cats = set()
        for d in S:
            cats |= set(d.get(ck, {}))
        combined, counts = {}, {}
        for c in cats:
            num = den = 0.0
            for d in S:
                if c in d.get(ck, {}):
                    cnt = d[ck][c]
                    num += d[gk][c] * cnt
                    den += cnt
            if den:
                combined[c] = num / den
                counts[c] = int(den)
        out[gk] = dict(sorted(combined.items()))
        out[ck] = dict(sorted(counts.items()))

    with open(tag_dir / "summary.json", "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(
        json.dumps(
            {k: out[k] for k in ("n_pairs", "total_judgments", "unparsed", "overall", "single_random")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
