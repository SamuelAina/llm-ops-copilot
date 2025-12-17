#!/usr/bin/env python
"""
Run evaluation of llm-ops-copilot models against gold cases.

Usage examples (from repo root):
  python run_eval.py --backend ollama
  python run_eval.py --backend openai
  python run_eval.py --backend hf
  python run_eval.py --backend all

Requirements:
- data/gold_cases.json exists
- data/taxonomy.json exists
- data/policies/ exists (optional)
- .env configured for selected backend(s)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import LLMConfig
from src.schemas import CaseRecord
from src.analyzer import CaseAnalyzer, load_taxonomy  # if your load_taxonomy lives elsewhere, adjust import

# Backends
from src.llm_backends import HFClient, OllamaClient, OpenAIClient


RUNS_DIR = Path("runs")
RUNS_DIR.mkdir(exist_ok=True)

DEFAULT_GOLD_PATH = Path("data/gold_cases.json")
DEFAULT_TAXONOMY_PATH = Path("data/taxonomy.json")
DEFAULT_POLICIES_DIR = Path("data/policies")


# -----------------------------
# Helpers
# -----------------------------

def now_stamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def safe_list(v: Any) -> List[Any]:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def normalize_str_list(v: Any) -> List[str]:
    """Normalize entities/risk flags to list[str] for fair comparison."""
    out = []
    for item in safe_list(v):
        if isinstance(item, str):
            out.append(item.strip())
        elif isinstance(item, dict):
            # If the model returned dicts, collapse to a stable string representation.
            # Example: {"type":"payment_reference","value":"88321"} -> "payment_reference:88321"
            t = str(item.get("type", "")).strip()
            val = str(item.get("value", "")).strip()
            if t and val:
                out.append(f"{t}:{val}")
            else:
                out.append(json.dumps(item, sort_keys=True))
        else:
            out.append(str(item).strip())
    # de-dup while preserving order
    seen = set()
    dedup = []
    for x in out:
        if x and x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def score_case(
    predicted: Dict[str, Any],
    expected: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Score a single case with a mix of exact-match and set similarity.
    expected is typically expected_analysis from gold_cases.json.
    """
    pred_cat = str(predicted.get("category", "")).strip()
    pred_pri = str(predicted.get("priority", "")).strip()
    pred_flags = normalize_str_list(predicted.get("risk_flags", []))
    pred_entities = normalize_str_list(predicted.get("entities", []))

    exp_cat = str(expected.get("category", "")).strip()
    exp_pri = str(expected.get("priority", "")).strip()
    exp_flags = normalize_str_list(expected.get("risk_flags", []))
    exp_entities = normalize_str_list(expected.get("entities", []))

    # Exact scores
    category_ok = 1 if (exp_cat and pred_cat == exp_cat) else 0
    priority_ok = 1 if (exp_pri and pred_pri == exp_pri) else 0

    # Set similarity
    flags_score = jaccard(pred_flags, exp_flags)
    entities_score = jaccard(pred_entities, exp_entities)

    # Weighted total (tweakable)
    # Category+priority are most important, then risk flags, then entities
    total = (0.35 * category_ok) + (0.35 * priority_ok) + (0.20 * flags_score) + (0.10 * entities_score)

    return {
        "pred_category": pred_cat,
        "pred_priority": pred_pri,
        "pred_risk_flags": pred_flags,
        "pred_entities": pred_entities,
        "exp_category": exp_cat,
        "exp_priority": exp_pri,
        "exp_risk_flags": exp_flags,
        "exp_entities": exp_entities,
        "category_ok": category_ok,
        "priority_ok": priority_ok,
        "risk_flags_score": round(flags_score, 4),
        "entities_score": round(entities_score, 4),
        "total_score": round(total, 4),
    }


def load_gold_cases(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("gold_cases.json must be a JSON array of cases")
    return data


def make_case_record(case_obj: Dict[str, Any]) -> CaseRecord:
    # Pydantic will parse created_at string if provided
    return CaseRecord(**case_obj)


# -----------------------------
# Backend factory
# -----------------------------

def build_client(backend: str, cfg: LLMConfig):
    backend = backend.lower()
    if backend in ("ollama", "qwen", "local"):
        return OllamaClient(cfg)
    if backend in ("hf", "huggingface", "phi2", "phi-2"):
        return HFClient(cfg)
    if backend in ("openai", "gpt"):
        if not cfg.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is missing in .env but backend=openai was selected")
        return OpenAIClient(cfg)
    raise ValueError(f"Unknown backend: {backend}")


# -----------------------------
# Main eval
# -----------------------------

def run_eval_for_backend(
    backend: str,
    gold_cases: List[Dict[str, Any]],
    taxonomy: Dict[str, Any],
    policies_dir: Path,
    cfg: LLMConfig,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    client = build_client(backend, cfg)

    analyzer = CaseAnalyzer(
        taxonomy=taxonomy,
        policies_dir=str(policies_dir),
        llm_client=client,
    )

    results: List[Dict[str, Any]] = []
    totals = []

    for item in gold_cases:
        case_obj = item.get("case") or item  # allow minimal gold format
        expected = item.get("expected_analysis") or {
            "category": item.get("expected_category", ""),
            "priority": item.get("expected_priority", ""),
            "risk_flags": item.get("expected_risk_flags", []),
            "entities": item.get("expected_entities", []),
        }

        case = make_case_record(case_obj)
        case_id = case.case_id

        # Run analyzer and capture errors without crashing evaluation
        pred = None
        raw = ""
        latency = None
        usage = {}
        error = None

        try:
            # analyzer.analyze returns (analysis, raw, latency, usage, error) in your latest design
            analysis, raw, latency, usage, error = analyzer.analyze(case)

            if analysis is None:
                pred = {}
            else:
                pred = analysis.model_dump()
        except Exception as e:
            error = f"{type(e).__name__}: {e}"

        # If parsing failed but raw exists, keep pred empty and score as 0
        if pred is None:
            pred = {}

        sc = score_case(predicted=pred, expected=expected)
        totals.append(sc["total_score"])

        results.append({
            "backend": getattr(client, "backend", backend),
            "model_name": getattr(client, "model_name", ""),
            "case_id": case_id,
            "latency_sec": latency,
            "usage": usage,
            "error": error,
            "raw_output": raw,
            "predicted": pred,
            "expected": expected,
            "score": sc,
        })

    avg_score = sum(totals) / len(totals) if totals else 0.0
    summary = {
        "backend": getattr(client, "backend", backend),
        "model_name": getattr(client, "model_name", ""),
        "cases": len(results),
        "avg_score": round(avg_score, 4),
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    return summary, results


def write_outputs(stamp: str, summaries: List[Dict[str, Any]], results: List[Dict[str, Any]]):
    json_path = RUNS_DIR / f"eval_results_{stamp}.json"
    csv_path = RUNS_DIR / f"eval_summary_{stamp}.csv"

    json_path.write_text(json.dumps({
        "summaries": summaries,
        "results": results,
    }, indent=2), encoding="utf-8")

    # Flat CSV summary (one row per case)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "backend", "model_name", "case_id",
            "avg_case_score",
            "category_ok", "priority_ok", "risk_flags_score", "entities_score",
            "latency_sec", "error",
        ])
        for r in results:
            sc = r.get("score", {})
            w.writerow([
                r.get("backend", ""),
                r.get("model_name", ""),
                r.get("case_id", ""),
                sc.get("total_score", 0.0),
                sc.get("category_ok", 0),
                sc.get("priority_ok", 0),
                sc.get("risk_flags_score", 0.0),
                sc.get("entities_score", 0.0),
                r.get("latency_sec", ""),
                r.get("error", "") or "",
            ])

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved CSV : {csv_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="all",
                        help="ollama | hf | openai | all (default: all)")
    parser.add_argument("--gold", default=str(DEFAULT_GOLD_PATH))
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY_PATH))
    parser.add_argument("--policies_dir", default=str(DEFAULT_POLICIES_DIR))
    args = parser.parse_args()

    gold_path = Path(args.gold)
    taxonomy_path = Path(args.taxonomy)
    policies_dir = Path(args.policies_dir)

    if not gold_path.exists():
        raise SystemExit(f"Missing gold cases file: {gold_path}")
    if not taxonomy_path.exists():
        raise SystemExit(f"Missing taxonomy file: {taxonomy_path}")

    cfg = LLMConfig.from_env()
    gold_cases = load_gold_cases(gold_path)
    taxonomy = json.loads(taxonomy_path.read_text(encoding="utf-8"))

    backends = []
    if args.backend.lower() == "all":
        backends = ["ollama", "openai", "hf"]
    else:
        backends = [args.backend.lower()]

    stamp = now_stamp()
    all_summaries = []
    all_results = []

    print("\n=== LLM Ops Copilot Evaluation ===")
    print(f"Gold cases : {gold_path}")
    print(f"Backends   : {', '.join(backends)}\n")

    for b in backends:
        print(f"\n--- Running backend: {b} ---")
        try:
            summary, results = run_eval_for_backend(
                backend=b,
                gold_cases=gold_cases,
                taxonomy=taxonomy,
                policies_dir=policies_dir,
                cfg=cfg,
            )
            all_summaries.append(summary)
            all_results.extend(results)
            print(f"Done: {summary['backend']} / {summary['model_name']}  avg_score={summary['avg_score']}")
        except Exception as e:
            print(f"FAILED backend={b}: {type(e).__name__}: {e}")

    # Print high-level summary
    print("\n=== Summary ===")
    for s in all_summaries:
        print(f"{s['backend']:>8} | {s['model_name']:<30} | cases={s['cases']:<3} | avg_score={s['avg_score']}")

    write_outputs(stamp, all_summaries, all_results)


if __name__ == "__main__":
    main()
