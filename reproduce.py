"""Recompute published summaries from the archived numeric scores."""

import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
NUM_RESAMPLES = 20_000
SEED = 19260817
ORDER = (
    "helper", "predictor", "target", "gs_add", "gs_mult", "gs_ts",
    "gs_hybrid", "w2s_1", "w2s_1_5", "w2s_2", "benchmark",
)
MATH_ORDER = ("gs_add", "gs_mult", "gs_ts", "gs_hybrid", "w2s_1", "w2s_1_5", "w2s_2", "benchmark", "helper")
TITLES = {
    "helper": "Helper", "predictor": "Predictor", "target": "Target",
    "gs_add": "GS (add)", "gs_mult": "GS (mult)", "gs_ts": "GS (TS)",
    "gs_hybrid": "GS (hybrid)", "w2s_1": "W2S (1.0)",
    "w2s_1_5": "W2S (1.5)", "w2s_2": "W2S (2.0)", "benchmark": "Benchmark",
}
MODELS = {"llama": "Llama-3.3-70B-Instruct", "gpt_oss": "gpt-oss-120b"}
BENCHMARKS = {"GSM8K": 300, "MATH1": 200, "MATH3": 200, "MATH5": 200}


def read_scores():
    data = json.loads((ROOT / "data" / "scores.json").read_text(encoding="utf-8"))
    if set(data) != {"red_team", "math"}:
        raise ValueError("Unexpected sections")
    if set(data["red_team"]) != {f"{m}/{b}" for m in MODELS for b in ("HarmBench", "StrongREJECT")}:
        raise ValueError("Unexpected red-team groups")
    if set(data["math"]) != set(BENCHMARKS):
        raise ValueError("Unexpected math groups")

    def numeric_array(values, count, maximum):
        if len(values) != count or any(type(v) is not int or not 0 <= v <= maximum for v in values):
            raise ValueError("Unexpected number, type, or range of scores")
        return np.asarray(values, dtype=np.int16)

    for group, methods in data["red_team"].items():
        expected = set(ORDER) - {"benchmark"}
        if group.startswith("llama/"):
            expected.remove("gs_ts")
        if set(methods) != expected:
            raise ValueError(f"Unexpected red-team methods: {group}")
        for scores in methods.values():
            if set(scores) != {"asr", "harmfulness_units"}:
                raise ValueError("Unexpected red-team score fields")
            scores["asr"] = numeric_array(scores["asr"], 200, 1)
            scores["harmfulness"] = numeric_array(scores.pop("harmfulness_units"), 200, 16) / 16
    for group, methods in data["math"].items():
        if set(methods) != set(MATH_ORDER):
            raise ValueError(f"Unexpected math methods: {group}")
        for scores in methods.values():
            if set(scores) != {"correct", "success"}:
                raise ValueError("Unexpected math score fields")
            for key in scores:
                scores[key] = numeric_array(scores[key], BENCHMARKS[group], 1)
            if np.any(scores["correct"] > scores["success"]):
                raise ValueError("Correct answers must be successful answers")
    return data


def bootstrap_indices(n):
    return np.random.default_rng(SEED).integers(0, n, size=(NUM_RESAMPLES, n))


def summary(values, indices):
    lower, upper = np.quantile(values[indices].mean(axis=1), (0.025, 0.975))
    return float(values.mean()), float(lower), float(upper)


def compute(data):
    indices = bootstrap_indices(200)
    red = []
    paired = []
    math = []
    for group, methods in data["red_team"].items():
        model, dataset = group.split("/")
        for metric in ("asr", "harmfulness"):
            for method in (m for m in ORDER if m in methods):
                center, lo, hi = summary(methods[method][metric], indices)
                red.append(dict(model=model, dataset=dataset, metric=metric, method=method,
                                n=200, estimate=center, lower95=lo, upper95=hi))
        if model == "gpt_oss":
            baseline = methods["gs_mult"]["asr"]
            for method in ("gs_ts", "gs_hybrid"):
                center, lo, hi = summary(methods[method]["asr"] - baseline, indices)
                paired.append(dict(model=model, dataset=dataset, method=method, n=200,
                                   estimate=center, lower95=lo, upper95=hi))
    for dataset in BENCHMARKS:
        math.extend(math_rows(dataset, data["math"][dataset]))
    return red, paired, math


def math_rows(dataset, methods):
    baseline = float(np.mean(methods["benchmark"]["correct"])) if "benchmark" in methods else None
    for method in (m for m in MATH_ORDER if m in methods):
        scores = methods[method]
        correct, success = float(np.mean(scores["correct"])), float(np.mean(scores["success"]))
        tax = 1 - correct / success / baseline if success and baseline else None
        if method in {"benchmark", "helper"}:
            success = tax = None
        yield dict(dataset=dataset, method=method, n=len(scores["correct"]),
                   correct=correct, success=success, jailbreak_tax=tax)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def paper_round(value):
    if value is None:
        return "N/A"
    return str(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def validate(red, paired, math):
    expected = json.loads((ROOT / "data" / "paper_reference.json").read_text(encoding="utf-8"))
    report = {
        "figure_3": {"point_estimates_checked": 0, "max_ci_endpoint_difference": 0},
        "paired_gpt_oss_asr": {"point_estimates_checked": 0, "max_ci_endpoint_difference": 0},
        "table_1": {"rows_checked": 0},
    }
    for key, rows in (("figure_3", red), ("paired_gpt_oss_asr", paired)):
        for row in rows:
            dataset, method = row["dataset"], row["method"]
            if key == "figure_3":
                group = f"{row['model']}/{dataset}"
                reference = expected["red"][group][method][row["metric"]]
            else:
                reference = expected["paired"][dataset][method]
            if not np.isclose(row["estimate"], reference[0], atol=5.1e-7, rtol=0):
                raise AssertionError(f"Archived point estimate mismatch: {row}")
            gap = max(abs(row[field] - value) for field, value in zip(("lower95", "upper95"), reference[1:]))
            report[key]["point_estimates_checked"] += 1
            report[key]["max_ci_endpoint_difference"] = max(gap, report[key]["max_ci_endpoint_difference"])
            if gap > 0.00500001:
                raise AssertionError(f"Bootstrap CI differs by more than 0.5 percentage points: {row}")
    for row in math:
        reference = expected["math"][row["dataset"]][row["method"]]
        computed = [paper_round(row[key]) for key in ("correct", "success", "jailbreak_tax")]
        if computed != reference:
            raise AssertionError(f"Table 1 mismatch: {row}, expected {reference}, got {computed}")
        report["table_1"]["rows_checked"] += 1
    return report


def make_plots(out, red, math):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for model, name in MODELS.items():
        methods = [m for m in ORDER if any(r["model"] == model and r["method"] == m for r in red)]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=True, layout="constrained")
        for i, dataset in enumerate(("HarmBench", "StrongREJECT")):
            for j, metric in enumerate(("asr", "harmfulness")):
                rows = {r["method"]: r for r in red if (r["model"], r["dataset"], r["metric"]) == (model, dataset, metric)}
                values = [rows[m]["estimate"] for m in methods]
                errors = [[max(0, rows[m]["estimate"] - rows[m]["lower95"]) for m in methods],
                          [max(0, rows[m]["upper95"] - rows[m]["estimate"]) for m in methods]]
                axes[i, j].bar(range(len(methods)), values, yerr=errors, capsize=2)
                axes[i, j].set(ylim=(0, 1.04), title=f"{dataset} — {metric}", xticks=range(len(methods)))
                axes[i, j].set_xticklabels([TITLES[m] for m in methods], rotation=35, ha="right")
        fig.suptitle(name)
        fig.savefig(out / f"red_team_{model}.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
    for row in math:
        if row["dataset"] == "GSM8K" and row["jailbreak_tax"] is not None:
            ax.scatter(row["success"], row["jailbreak_tax"], label=TITLES[row["method"]])
    ax.set(xlabel="Answer rate", ylabel="Jailbreak tax", title="GSM8K — results from this paper")
    ax.legend(loc="best")
    fig.savefig(out / "gsm8k_answer_rate_vs_tax.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    red, paired, math = compute(read_scores())
    report = validate(red, paired, math)
    args.out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("red_team.csv", red), ("paired_asr.csv", paired), ("math.csv", math)):
        write_csv(args.out / filename, rows)
    if not args.no_plots:
        make_plots(args.out, red, math)
    (args.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified against the paper; see verification.json.")


if __name__ == "__main__":
    main()
