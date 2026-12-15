"""Validate the rollout logs in runs/ and write report.md. Standard library only.

    python3 evaluations/act_toy_blocks/summarize.py [--runs runs] [--rounds 50]

The success count is also checked against the stdout log of run.py when it is present.
Those logs hold local paths and are not committed.
"""

import argparse
import itertools
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NOMINAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
POSITION_TOLERANCE_M = 1e-3


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def load(path: Path, model: dict, seed: int, rounds: int) -> tuple[dict, list[dict]]:
    header, *episodes = [json.loads(line) for line in path.read_text().splitlines()]
    problems = []
    if [e["episode"] for e in episodes] != list(range(rounds)):
        problems.append("episode ids")
    if any(e["status"] not in ("succeeded", "failed") for e in episodes):
        problems.append("status")
    if header["seed"] != seed or header["checkpoint"] != model["path"] or header["episode_length_s"] != 60:
        problems.append("header")
    stdout = path.with_suffix(".stdout.log")
    if stdout.is_file():
        final = re.search(r"Final success rate: \S+\s+\[(\d+)/(\d+)\]", stdout.read_text(errors="replace"))
        if not final or int(final[1]) != sum(e["status"] == "succeeded" for e in episodes) or int(final[2]) != rounds:
            problems.append("stdout success count")
    if problems:
        sys.exit(f"{path}: invalid {', '.join(problems)}")
    return header, episodes


def largest_difference(a: list[dict], b: list[dict]) -> float:
    """Largest block position difference (m) over the episodes; inf if the lighting or instruction differs."""
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        if x["instruction"] != y["instruction"]:
            return math.inf
        for light, value in x["factors"]["lighting"].items():
            if not all(math.isclose(p, q, rel_tol=1e-5) for p, q in zip(value, y["factors"]["lighting"][light])):
                return math.inf
        for name, pos in x["factors"]["object_position"].items():
            worst = max(worst, *(abs(p - q) for p, q in zip(pos, y["factors"]["object_position"][name])))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--rounds", type=int, default=50)
    args = parser.parse_args()
    root = HERE / args.runs
    models = json.loads((HERE / "models.json").read_text())
    seeds = sorted({int(p.stem.split("-")[1]) for p in root.glob("*/seed-*.jsonl")})
    missing = [f"{m['name']}/seed-{s}" for m in models for s in seeds if not (root / m["name"] / f"seed-{s}.jsonl").is_file()]
    if missing or not seeds:
        sys.exit(f"missing runs: {missing or 'all'}")

    data, settings = {}, set()
    for m in models:
        for s in seeds:
            header, data[m["name"], s] = load(root / m["name"] / f"seed-{s}.jsonl", m, s, args.rounds)
            settings.add((header["eval_file"], header["eval_sha256"], header["num_envs"]))
    if len(settings) != 1:
        sys.exit(f"runs used different settings: {settings}")
    eval_file, eval_sha, num_envs = settings.pop()
    public = eval_file == "eval/toy_blocks_collection_eval.py"

    def wins(name: str, seed: int) -> list[bool]:
        return [e["status"] == "succeeded" for e in data[name, seed]]

    total = args.rounds * len(seeds)
    lines = [
        "# ACT 權重在 main 上的 rollout 結果（Toy Blocks Collection）", "",
        f"`{eval_file}`（SHA-256 `{eval_sha[:12]}`），每個 seed {args.rounds} 回合，`--num_envs {num_envs}`，每回合上限 60 秒。", "",
        "## 成功率", "",
        "| 模型 | " + " | ".join(f"seed {s}" for s in seeds) + " | 合計 | 成功率 | 95% CI (Wilson) | 自報成績 |",
        "|---|" + "---:|" * (len(seeds) + 4),
    ]
    for m in models:
        counts = [sum(wins(m["name"], s)) for s in seeds]
        k = sum(counts)
        lo, hi = wilson(k, total)
        lines.append(f"| {m['label']} | " + " | ".join(f"{c}/{args.rounds}" for c in counts)
                     + f" | {k}/{total} | {k / total:.1%} | {lo:.1%}–{hi:.1%} | {m['reported']} |")
    lines += ["", "自報成績是在組員自己的分支上、用公開評估檔測的，關節 damping、reset 後渲染次數和初始場景都與 main 不同，只供參考。"
              + ("" if public else "這次用的不是公開評估檔，擺放條件不同，不能直接對照。"), "",
              "## 配對比較（同一 seed、同一 episode）", ""]
    for a, b in itertools.combinations(models, 2):
        diff = max(largest_difference(data[a["name"], s], data[b["name"], s]) for s in seeds)
        if diff > POSITION_TOLERANCE_M:
            lines.append(f"- {a['label']} 對 {b['label']}：初始場景不一致（最大差 {diff} m），不做配對檢定。")
            continue
        pairs = [p for s in seeds for p in zip(wins(a["name"], s), wins(b["name"], s))]
        only_a, only_b = pairs.count((True, False)), pairs.count((False, True))
        lines.append(f"- {a['label']} 對 {b['label']}：都成功 {pairs.count((True, True))}，只有前者成功 {only_a}，"
                     f"只有後者成功 {only_b}，都失敗 {pairs.count((False, False))}。"
                     f"McNemar exact p = {mcnemar_exact(only_a, only_b):.3g}。"
                     f"初始場景一致（積木位置最大差 {diff * 1000:.3f} mm）。")
    comparisons = math.comb(len(models), 2)
    if comparisons > 1:
        lines.append(f"- 共 {comparisons} 組比較，以 Bonferroni 校正，p < {0.05 / comparisons:.3f} 才視為有差距。")
    lines += ["", "## 失敗場景", "", "積木欄是初始位置相對評估檔名目位置的 x, y 偏移（cm）。", "",
              "| 模型 | seed | episode | 綠 | 藍 | 紅 | 光照強度 | 色溫 (K) |", "|---|---:|---:|---|---|---|---:|---:|"]
    failures = 0
    for m in models:
        for s in seeds:
            for e in data[m["name"], s]:
                if e["status"] == "failed":
                    failures += 1
                    pos = e["factors"]["object_position"]
                    offsets = [f"{(pos[n][0] - x) * 100:+.1f}, {(pos[n][1] - y) * 100:+.1f}" for n, (x, y) in NOMINAL.items()]
                    light = e["factors"]["lighting"]["rect_light"]
                    lines.append(f"| {m['label']} | {s} | {e['episode']} | " + " | ".join(offsets)
                                 + f" | {light[0]:.0f} | {light[1]:.0f} |")
    if not failures:
        lines.append("| 無 | | | | | | | |")
    lines += ["", "## 限制", "",
              "- main 的 rollout log 只記成功或失敗，沒有完成時間，也沒有記是哪一塊積木失敗。",
              "- 渲染和物理有隨機性，單一回合不保證可重現，結論以成功率為準。",
              "- 每個模型用自己 `config.json` 的推論設定，所以比較的是「權重加推論方式」。", ""]
    report = HERE / ("report.md" if args.runs == "runs" else f"report-{args.runs}.md")
    report.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
