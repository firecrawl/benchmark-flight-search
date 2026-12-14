#!/usr/bin/env python3
"""Blind cross-provider constraint grader for the 60-task flight-search benchmark.

Grades each run answer independently with GPT-5.4 (cross-provider relative to the
Claude Sonnet 5.5 benchmark arms) with all arm/tool/timing metadata stripped.
Classifies each answer as:
  - pass:    all explicit prompt constraints satisfied with live USD pricing
  - partial: live prices reported, but >=1 constraint missed or estimated
  - fail:    empty answer, blocked, wrong route/dates, or no live quote

Usage:
  python3 grade.py --tasks tasks.json --results results/run_60.jsonl --out results/grades.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import threading
from pathlib import Path
from typing import Any

import openai

JUDGE_MODEL = "gpt-5.4"
REPO_DIR = Path(__file__).resolve().parent
WRITE_LOCK = threading.Lock()

SYSTEM_PROMPT = """You are a strict, impartial benchmark grader evaluating a travel search answer against a user prompt.
You do NOT know which system produced the answer. Grade ONLY the answer text against every explicit constraint in the prompt.

Rules:
1. Check every explicit constraint: origin/destination airports, exact dates, passenger count (adults + children), nonstop/max-stops, airline/alliance, baggage inclusion, cabin class, budget cap, hotel/stay requirements, loyalty points, and travel advisories.
2. Live USD pricing is required. If the answer explicitly admits it could not get a live quote and instead estimates (e.g. "$179 x 5"), or fails to price requested children/passengers, or prices hotels for 2 adults when 1 adult was asked, mark "partial" (or "fail" if no live quote at all).
3. If the answer contains non-USD prices like Brazilian reais (R$) without USD, note used_non_usd=true.
4. Verdicts:
   - "pass": Every explicit constraint in the prompt is addressed with live USD prices (minor formatting differences are fine; if a prompt asks for something that genuinely does not exist in reality such as a nonstop route with no carriers and the answer correctly explains that with live verification, that is "pass").
   - "partial": Some live prices are given, but one or more explicit constraints were missed, substituted (e.g. 4 adults instead of 2 adults + 2 children, or 2-adult hotel for a 1-adult request), estimated, or left unpriced (e.g. missing points price or missing one of the compared destinations/dates).
   - "fail": Empty answer, refusal/error without live prices, wrong route/dates, or completely off-task.

Return ONLY valid JSON with keys:
{
  "verdict": "pass" | "partial" | "fail",
  "lowest_usd_price": number | null,
  "winner_label": string | null,
  "used_estimate": boolean,
  "used_non_usd": boolean,
  "missed_constraints": [string],
  "rationale": string
}"""


def grade_one(client: openai.OpenAI, task: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    answer = (row.get("answer") or "").strip()
    if not answer or not row.get("completed"):
        return {
            "task_id": row["task_id"],
            "arm": row["arm"],
            "judge_model": JUDGE_MODEL,
            "verdict": "fail",
            "lowest_usd_price": None,
            "winner_label": None,
            "used_estimate": False,
            "used_non_usd": False,
            "missed_constraints": ["no answer / run did not complete"],
            "rationale": f"Run did not produce an answer (failure_class={row.get('failure_class', 'unknown')}).",
        }

    user_msg = (
        f"TASK PROMPT:\n{task['prompt']}\n\n"
        f"CANDIDATE ANSWER:\n{answer}\n\n"
        "Grade the candidate answer strictly against every constraint in the task prompt."
    )
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        max_completion_tokens=600,
    )
    raw = resp.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    verdict = parsed.get("verdict", "fail")
    if verdict not in ("pass", "partial", "fail"):
        verdict = "fail"
    return {
        "task_id": row["task_id"],
        "arm": row["arm"],
        "judge_model": JUDGE_MODEL,
        "verdict": verdict,
        "lowest_usd_price": parsed.get("lowest_usd_price"),
        "winner_label": parsed.get("winner_label"),
        "used_estimate": bool(parsed.get("used_estimate", False)),
        "used_non_usd": bool(parsed.get("used_non_usd", False)) or ("R$" in answer),
        "missed_constraints": list(parsed.get("missed_constraints") or []),
        "rationale": str(parsed.get("rationale") or ""),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind cross-provider grading of benchmark answers.")
    ap.add_argument("--tasks", default=str(REPO_DIR / "tasks.json"))
    ap.add_argument("--results", default=str(REPO_DIR / "results" / "run_60.jsonl"))
    ap.add_argument("--out", default=str(REPO_DIR / "results" / "grades.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    tasks = {t["id"]: t for t in json.loads(Path(args.tasks).read_text())}
    rows = [json.loads(line) for line in Path(args.results).read_text().splitlines() if line.strip()]

    # Randomize grading order so arm order never leaks
    rng = random.Random(42)
    shuffled = list(rows)
    rng.shuffle(shuffled)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    client = openai.OpenAI()
    results: list[dict[str, Any]] = []

    def _work(row: dict[str, Any]) -> dict[str, Any]:
        g = grade_one(client, tasks[row["task_id"]], row)
        with WRITE_LOCK:
            print(f"[GRADE] {g['task_id']} ({g['arm']}): {g['verdict']} | price={g['lowest_usd_price']} | {g['rationale'][:90]}", flush=True)
        return g

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for g in ex.map(_work, shuffled):
            results.append(g)

    # Sort deterministically by (task_id, arm) before saving
    results.sort(key=lambda r: (r["task_id"], r["arm"]))
    with out_path.open("w") as f:
        for g in results:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    # Summary
    for arm in sorted({r["arm"] for r in results}):
        sub = [r for r in results if r["arm"] == arm]
        p = sum(1 for r in sub if r["verdict"] == "pass")
        pa = sum(1 for r in sub if r["verdict"] == "partial")
        fa = sum(1 for r in sub if r["verdict"] == "fail")
        print(f"SUMMARY {arm}: pass={p}/{len(sub)} ({p/len(sub)*100:.1f}%), partial={pa}, fail={fa}")


if __name__ == "__main__":
    main()
