#!/usr/bin/env python3
"""Evaluate Castle5000 SearchEngine on Excel KIS queries (P@k, R@k, MAP, MRR, nDCG@k)."""

from __future__ import annotations

import argparse
import asyncio
import math
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import get_settings
from backend.app.metadata import MetadataStore
from backend.app.search import SearchEngine


def normalize_id(raw: object) -> str | None:
    if pd.isna(raw):
        return None
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None
    # Strip trailing .0 if Excel parsed as float
    if s.endswith(".0"):
        s = s[:-2]
    if not s.lower().endswith(".jpg"):
        s = f"{s}.jpg"
    # Normalize hour to 2 digits (e.g. 9_370.jpg -> 09_370.jpg)
    stem = s[:-4]
    if "_" in stem:
        h, f = stem.split("_", 1)
        if h.isdigit():
            s = f"{int(h):02d}_{f}.jpg"
    return s


def load_kis_tasks(excel_path: Path, use_last_hint: bool = False) -> list[dict]:
    df = pd.read_excel(excel_path, sheet_name="KIS")
    df["ID"] = df["ID"].ffill()
    df["Query"] = df["Query"].ffill()

    tasks: list[dict] = []
    for task_id, group in df.groupby("ID", sort=True):
        query_vals = group["Query"].dropna().astype(str).str.strip().tolist()
        hint_vals = group["Hint"].dropna().astype(str).str.strip().tolist()

        if use_last_hint and hint_vals:
            query_text = hint_vals[-1]
        elif query_vals:
            query_text = query_vals[0]
        elif hint_vals:
            query_text = hint_vals[0]
        else:
            continue

        gt_set: set[str] = set()
        for val in group["Ground-truth"].tolist():
            norm = normalize_id(val)
            if norm:
                gt_set.add(norm)

        if not gt_set:
            continue

        tasks.append(
            {
                "id": int(task_id) if float(task_id).is_integer() else task_id,
                "query": query_text,
                "ground_truth": sorted(gt_set),
            }
        )
    return tasks


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return sum(1 for item in ranked[:k] if item in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for item in ranked[:k] if item in relevant) / len(relevant)


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for i, item in enumerate(ranked, start=1):
        if item in relevant:
            hits += 1
            sum_prec += hits / i
    return sum_prec / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, item in enumerate(ranked[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


async def run_eval(excel_path: Path, out_csv: Path, top_k: int, use_last_hint: bool) -> None:
    tasks = load_kis_tasks(excel_path, use_last_hint=use_last_hint)
    print(f"Loaded {len(tasks)} KIS tasks from {excel_path} (use_last_hint={use_last_hint})")

    settings = get_settings()
    metadata_store = MetadataStore(settings.metadata_path)
    engine = SearchEngine(settings, metadata_store)

    rows: list[dict] = []
    for task in tasks:
        rel = set(task["ground_truth"])
        results, took_ms, translated = await engine.search_with_meta(task["query"], top_k)
        ranked_ids = [r["id"] for r in results]

        first_rank = next((i for i, iid in enumerate(ranked_ids, start=1) if iid in rel), None)
        row = {
            "ID": task["id"],
            "Query": task["query"],
            "Translated_EN": translated or "",
            "Num_GT": len(rel),
            "First_Rank": first_rank if first_rank is not None else f">{top_k}",
            "P@5": round(precision_at_k(ranked_ids, rel, 5), 4),
            "P@10": round(precision_at_k(ranked_ids, rel, 10), 4),
            "R@10": round(recall_at_k(ranked_ids, rel, 10), 4),
            "R@50": round(recall_at_k(ranked_ids, rel, 50), 4),
            "R@100": round(recall_at_k(ranked_ids, rel, 100), 4),
            "AP": round(average_precision(ranked_ids, rel), 4),
            "RR": round(reciprocal_rank(ranked_ids, rel), 4),
            "nDCG@10": round(ndcg_at_k(ranked_ids, rel, 10), 4),
            "nDCG@50": round(ndcg_at_k(ranked_ids, rel, 50), 4),
            "Took_ms": took_ms,
        }
        rows.append(row)
        print(
            f"[Task {row['ID']:>2}] Rank={str(row['First_Rank']):>4} | "
            f"R@10={row['R@10']:.2f} | RR={row['RR']:.2f} | nDCG@10={row['nDCG@10']:.2f} | {row['Query'][:40]}"
        )

    out_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("\n===== SUMMARY METRICS (MEAN OVER KIS TASKS) =====")
    for col in ["P@5", "P@10", "R@10", "R@50", "R@100", "AP", "RR", "nDCG@10", "nDCG@50"]:
        label = "MAP" if col == "AP" else ("MRR" if col == "RR" else col)
        print(f"  {label:<8}: {out_df[col].mean():.4f}")
    print(f"  Avg Time: {out_df['Took_ms'].mean():.1f} ms")
    print(f"Saved detailed report to {out_csv}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--excel", type=Path, required=True, help="Path to Query cuộc thi cuối kì.xlsx")
    p.add_argument("--out-csv", type=Path, default=Path("logs/eval_kis_report.csv"))
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument(
        "--use-last-hint",
        action="store_true",
        help="Use the most detailed Hint instead of the initial Query column",
    )
    args = p.parse_args()
    asyncio.run(run_eval(args.excel, args.out_csv, args.top_k, args.use_last_hint))


if __name__ == "__main__":
    main()