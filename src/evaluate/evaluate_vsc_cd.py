# SER Contrastive Decoding Results Script
# e.g.
# python src/evaluate/evaluate_vsc_cd.py --strategy highpass_tilt
# python src/evaluate/evaluate_vsc_cd.py --strategy bias_label_collapse

import argparse
import json
import os
from collections import Counter, defaultdict

CLASSES = ("cough", "laughter", "sigh", "sneeze", "sniff", "throat clearing")

def load_jsonl(path):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def metrics(rows, collapse_word="sneeze"):
    n = len(rows)
    if n == 0:
        return None
    acc = collapse = invalid = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    pred_dist = Counter()
    for r in rows:
        gt = r["ground_truth"].lower().strip()
        pred = r["model_prediction"].lower().strip()
        per_class_total[gt] += 1
        pred_dist[pred] += 1
        if gt == pred:
            acc += 1
            per_class_correct[gt] += 1
        if collapse_word in pred:
            collapse += 1
        if pred not in CLASSES:
            invalid += 1
    return {
        "n": n,
        "acc": acc / n * 100,
        "collapse_pct": collapse / n * 100,
        "invalid_pct": invalid / n * 100,
        "per_class": {
            c: (per_class_correct[c] / per_class_total[c] * 100 if per_class_total[c] else 0.0)
            for c in per_class_total
        },
        "per_class_total": dict(per_class_total),
        "per_class_correct": dict(per_class_correct),
        "pred_dist": pred_dist,
    }

def gt_distribution(rows):
    gts = [r["ground_truth"].lower().strip() for r in rows]
    return Counter(gts), len(gts)

def print_sweep_table(results_dir, file_pattern, alphas, natural_collapse,
                      collapse_word, baseline_m=None):
    header = (
        f"{'α':<5} | {'N':<4} | {'Acc%':<6} | {collapse_word.capitalize()[:3]+'%':<6} | {'gap':<7} | "
        f"{'Inv%':<6} | "
        + " ".join(f"{c[:3]:>7}" for c in CLASSES)
    )
    print(header)
    print("-" * len(header))

    if baseline_m is not None:
        gap = baseline_m["collapse_pct"] - natural_collapse
        cells = " ".join(
            f"{baseline_m['pred_dist'].get(c, 0):>4d}/{baseline_m['per_class_correct'].get(c, 0):>2d}"
            for c in CLASSES
        )
        print(
            f"{'base':<5} | {baseline_m['n']:<4} | {baseline_m['acc']:<6.2f} | "
            f"{baseline_m['collapse_pct']:<6.2f} | {gap:>+5.1f}pp | "
            f"{baseline_m['invalid_pct']:<6.2f} | {cells}"
        )
        print("-" * len(header))

    for a in alphas:
        formatted_a = f"{a:.1f}"
        path = os.path.join(results_dir, file_pattern.format(a=formatted_a))
        
        if not os.path.exists(path):
            path = os.path.join(results_dir, file_pattern.format(a=str(a)))

        rows = load_jsonl(path)
        if rows is None:
            continue
            
        m = metrics(rows, collapse_word=collapse_word)
        gap = m["collapse_pct"] - natural_collapse
        cells = " ".join(
            f"{m['pred_dist'].get(c, 0):>4d}/{m['per_class_correct'].get(c, 0):>2d}"
            for c in CLASSES
        )
        print(
            f"{formatted_a:<5} | {m['n']:<4} | {m['acc']:<6.2f} | "
            f"{m['collapse_pct']:<6.2f} | {gap:>+5.1f}pp | "
            f"{m['invalid_pct']:<6.2f} | {cells}"
        )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/vsc_results", help="Path to results folder")
    ap.add_argument("--strategy", required=True, help="Strategy name (e.g., highpass_tilt, bias_label_collapse_sneeze)")
    ap.add_argument("--collapse-word", default="sneeze", help="Label used as the collapse reference")
    args = ap.parse_args()

    base_path = os.path.join(args.results_dir, "results_vsc_zero_shot.jsonl")
    base_rows = load_jsonl(base_path)

    if base_rows is None:
        print(f"[!] Baseline zero_shot file not found: {base_path}")
        return

    strategy_dir = os.path.join(args.results_dir, args.strategy)
    prefix = f"results_vsc_{args.strategy}_alpha_"
    alphas = []
    
    if os.path.isdir(strategy_dir):
        for fname in os.listdir(strategy_dir):
            if fname.startswith(prefix) and fname.endswith(".jsonl"):
                alpha_str = fname[len(prefix):-len(".jsonl")]
                try:
                    alphas.append(float(alpha_str))
                except ValueError:
                    pass
    alphas.sort()

    if not alphas:
        print(f"[!] No alpha files found in '{strategy_dir}' with prefix '{prefix}'.")
        return

    dist, total = gt_distribution(base_rows)
    natural_collapse = dist.get(args.collapse_word, 0) / total * 100
    base_m = metrics(base_rows, collapse_word=args.collapse_word)

    print("=" * 115)
    print(f"VSC Alpha sweep — [{args.strategy}]  ({args.strategy.replace('_', ' ')} strategy)")
    print("=" * 115)
    print("  Note: cou/lau/sig/sne/sni/thr cell format: pred_count / correct_count")

    file_pattern = f"results_vsc_{args.strategy}_alpha_{{a}}.jsonl"

    print_sweep_table(
        results_dir=strategy_dir,
        file_pattern=file_pattern,
        alphas=alphas,
        natural_collapse=natural_collapse,
        collapse_word=args.collapse_word,
        baseline_m=base_m,
    )

if __name__ == "__main__":
    main()