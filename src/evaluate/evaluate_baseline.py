# SER/VSC Baseline Results Script
# e.g.
# python src/evaluate/evaluate_baseline.py --dir results/ser_results --type ser
# python src/evaluate/evaluate_baseline.py --dir results/vsc_results --type vsc

import argparse
import json
import os
from collections import Counter, defaultdict

SER_CLASSES = ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise")
VSC_CLASSES = ("cough", "laughter", "sigh", "sneeze", "sniff", "throat clearing")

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

def calculate_metrics(rows, classes, collapse_word):
    n = len(rows)
    if n == 0: return None
    
    acc = collapse = invalid = 0
    per_class_correct = defaultdict(int)
    pred_dist = Counter()
    
    for r in rows:
        gt = r["ground_truth"].lower().strip()
        pred = r["model_prediction"].lower().strip()
        
        pred_dist[pred] += 1
        if gt == pred:
            acc += 1
            per_class_correct[gt] += 1
        if collapse_word in pred:
            collapse += 1
        if pred not in classes:
            invalid += 1
            
    return {
        "n": n,
        "acc": acc / n * 100,
        "collapse_pct": collapse / n * 100,
        "invalid_pct": invalid / n * 100,
        "per_class_correct": dict(per_class_correct),
        "pred_dist": pred_dist,
    }

def print_table(results_dir, dataset_type, collapse_word):
    classes = SER_CLASSES if dataset_type == "ser" else VSC_CLASSES
    prefix = f"results_{dataset_type}_"
    
    base_file = f"{prefix}zero_shot.jsonl"
    base_path = os.path.join(results_dir, base_file)
    base_rows = load_jsonl(base_path)
    
    if not base_rows:
        print(f"[!] Baseline file not found: {base_path}")
        return

    base_m = calculate_metrics(base_rows, classes, collapse_word)
    natural_collapse = base_m["collapse_pct"]

    col_width = 7 if dataset_type == "vsc" else 6
    header = (
        f"{'Strategy':<25} | {'Acc%':<6} | {collapse_word[:3].capitalize()+'%':<6} | {'Gap':<7} | "
        + " ".join(f"{c[:3]:>{col_width}}" for c in classes)
    )
    print("=" * len(header))
    print(f"Dataset: {dataset_type.upper()} | Target: {collapse_word}")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    files = [f for f in os.listdir(results_dir) 
             if f.startswith(prefix) and f.endswith(".jsonl") and os.path.isfile(os.path.join(results_dir, f))]
    
    files.sort(key=lambda x: (x != base_file, x))

    for fname in files:
        strategy_name = fname[len(prefix):-len(".jsonl")]
        path = os.path.join(results_dir, fname)
        
        rows = load_jsonl(path)
        if not rows: continue
        
        m = calculate_metrics(rows, classes, collapse_word)
        gap = m["collapse_pct"] - natural_collapse
        
        cells = " ".join(
            f"{m['pred_dist'].get(c, 0):>{col_width-3}}/{m['per_class_correct'].get(c, 0):>2}"
            for c in classes
        )
        
        print(
            f"{strategy_name:<25} | {m['acc']:<6.2f} | "
            f"{m['collapse_pct']:<6.2f} | {gap:>+5.1f}pp | {cells}"
        )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="e.g., results/ser_results")
    parser.add_argument("--type", choices=["ser", "vsc"], required=True, help="Dataset type")
    parser.add_argument("--label", default=None, help="Collapse target label")
    args = parser.parse_args()

    collapse_label = args.label
    if collapse_label is None:
        collapse_label = "neutral" if args.type == "ser" else "sneeze"

    print_table(args.dir, args.type, collapse_label)

if __name__ == "__main__":
    main()