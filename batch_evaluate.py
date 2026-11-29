#!/usr/bin/env python3
"""Batch evaluation of the NASA RAG system on a test set.

For every question in evaluation_dataset.txt (or test_questions.json):
retrieve context from ChromaDB, generate an answer, and score it with RAGAS.
Prints a summary per question and the mean / min / max of each metric, and saves
results/batch_evaluation.json and results/batch_evaluation.csv.

Usage:
    python batch_evaluate.py --dataset evaluation_dataset.txt --k 5
"""
import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

import llm_client
import rag_client
import ragas_evaluator


def load_dataset(path: str) -> List[Dict]:
    """Load questions from evaluation_dataset.txt (blocks of 'Key: value' lines) or a JSON list."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if p.suffix.lower() == ".json":
        items = json.loads(p.read_text(encoding="utf-8"))
    else:
        items, current = [], {}
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                if current:
                    items.append(current)
                    current = {}
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                current[key.strip().lower().replace(" ", "_")] = value.strip()
        if current:
            items.append(current)
    questions = [i for i in items if i.get("question")]
    if not questions:
        raise ValueError(f"No questions found in {path}")
    return questions


def main():
    parser = argparse.ArgumentParser(description="Batch RAGAS evaluation of the NASA RAG system")
    parser.add_argument("--dataset", default="evaluation_dataset.txt")
    parser.add_argument("--chroma-dir", default="./chroma_db_openai")
    parser.add_argument("--collection-name", default="nasa_space_missions_text")
    parser.add_argument("--k", type=int, default=5, help="Documents to retrieve per question")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    questions = load_dataset(args.dataset)
    collection, ok, error = rag_client.initialize_rag_system(args.chroma_dir, args.collection_name)
    if not ok:
        raise SystemExit(f"Could not open the ChromaDB collection: {error}. Run embedding_pipeline.py first.")

    rows = []
    for n, item in enumerate(questions, start=1):
        q = item["question"]
        mission = item.get("mission")
        docs, metas, answer = [], [], ""
        try:
            result = rag_client.retrieve_documents(collection, q, args.k, mission_filter=mission)
            docs = result["documents"][0] if result else []
            metas = result["metadatas"][0] if result else []
            context = rag_client.format_context(docs, metas)
            answer = llm_client.generate_response(None, q, context, [], args.model)
            scores = ragas_evaluator.evaluate_response_quality(q, answer, docs, reference=item.get("expected_answer"))
        except Exception as e:  # keep going: record the failure and evaluate the remaining questions
            scores = {"error": f"{type(e).__name__}: {e}"}
        rows.append({
            "id": n,
            "category": item.get("category", ""),
            "mission_filter": mission or "all",
            "question": q,
            "expected_answer": item.get("expected_answer", ""),
            "answer": answer,
            "sources": [f"{m.get('mission')}/{m.get('source')}#{m.get('chunk_index')}" for m in metas],
            "scores": scores,
        })
        shown = {k: v for k, v in scores.items() if isinstance(v, (int, float))}
        print(f"\n[{n}] ({item.get('category', '-')}) {q}")
        print(f"    sources: {', '.join(rows[-1]['sources'])}")
        print(f"    answer: {answer[:300].replace(chr(10), ' ')}{'...' if len(answer) > 300 else ''}")
        print(f"    scores: {json.dumps(shown)}" + (f"  error: {scores['error']}" if 'error' in scores else ""))

    metric_names = sorted({k for r in rows for k, v in r["scores"].items() if isinstance(v, (int, float))})
    summary = {}
    for name in metric_names:
        values = [r["scores"][name] for r in rows if isinstance(r["scores"].get(name), (int, float))]
        summary[name] = {
            "mean": round(statistics.mean(values), 4),
            "min": round(min(values), 4),
            "max": round(max(values), 4),
            "n": len(values),
        }

    print("\n=== Aggregate over", len(rows), "questions ===")
    for name, s in summary.items():
        print(f"{name:20s} mean {s['mean']:.3f}  min {s['min']:.3f}  max {s['max']:.3f}  (n={s['n']})")

    out = Path(args.out_dir)
    out.mkdir(exist_ok=True)
    (out / "batch_evaluation.json").write_text(json.dumps({"summary": summary, "questions": rows}, indent=2), encoding="utf-8")
    try:
        import pandas as pd
        flat = [{**{k: v for k, v in r.items() if k != "scores"}, **r["scores"]} for r in rows]
        pd.DataFrame(flat).to_csv(out / "batch_evaluation.csv", index=False)
    except ImportError:
        pass
    print(f"\nSaved {out / 'batch_evaluation.json'}")


if __name__ == "__main__":
    main()
