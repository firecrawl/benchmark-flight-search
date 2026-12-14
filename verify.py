#!/usr/bin/env python3
"""Verify benchmark artifacts and reproduce every published metric from results/run_60.jsonl and results/grades.jsonl."""
from __future__ import annotations

import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS_PATH = ROOT / "tasks.json"
RESULTS_PATH = ROOT / "results" / "run_60.jsonl"
GRADES_PATH = ROOT / "results" / "grades.jsonl"

# Firecrawl credit rates (USD/credit)
STANDARD_ANNUAL_CREDIT_USD = 0.00083  # $83/mo for 100k credits
HOBBY_MONTHLY_CREDIT_USD = 0.00633    # $19/mo for 3k credits


def bootstrap_median_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    med = statistics.median(values)
    boots = sorted(statistics.median(rng.choices(values, k=n)) for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return (med, lo, hi)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> int:
    tasks = json.loads(TASKS_PATH.read_text())
    rows = load_jsonl(RESULTS_PATH)
    grades = load_jsonl(GRADES_PATH) if GRADES_PATH.exists() else []

    assert len(tasks) == 60, f"Expected 60 tasks, got {len(tasks)}"
    task_ids = {t["id"] for t in tasks}

    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        assert r["task_id"] in task_ids, f"Unknown task_id: {r['task_id']}"
        assert r.get("started_at") and r.get("finished_at"), f"Missing timestamps on {r['task_id']}/{r['arm']}"
        assert r.get("ip_country") == "US", f"Non-US ip_country={r.get('ip_country')} on {r['task_id']}/{r['arm']}"
        assert "R$" not in (r.get("answer") or ""), f"BRL currency leaked into {r['task_id']}/{r['arm']}"
        by_arm[r["arm"]][r["task_id"]] = r

    grade_map: dict[tuple[str, str], dict] = {(g["task_id"], g["arm"]): g for g in grades}

    alex = by_arm["alexandria"]
    gf = by_arm["browser_google_flights"]
    assert len(alex) == 60 and len(gf) == 60, f"Expected 60 per arm, got alex={len(alex)}, gf={len(gf)}"

    print(f"Verified {len(tasks)} tasks, {len(rows)} runs, {len(grades)} blind grades (100% US IP, 0 BRL leaks).")
    print()

    # Per-arm summary
    for arm_name, arm_rows in [("alexandria", alex), ("browser_google_flights", gf)]:
        vals = list(arm_rows.values())
        comp = [r for r in vals if r["completed"]]
        walls = [r["wall_s"] for r in comp]
        llm_costs = [r["llm_cost_usd"] for r in comp]
        fc = Counter(r.get("failure_class", "none") for r in vals)
        g_counts = Counter(grade_map[(r["task_id"], arm_name)]["verdict"] for r in vals if (r["task_id"], arm_name) in grade_map)
        w_med, w_lo, w_hi = bootstrap_median_ci(walls)
        c_med, c_lo, c_hi = bootstrap_median_ci(llm_costs)
        print(f"=== {arm_name} (n={len(vals)}) ===")
        print(f"  Completed (non-empty): {len(comp)}/{len(vals)} ({len(comp)/len(vals)*100:.1f}%) | failure_class={dict(fc)}")
        if g_counts:
            p = g_counts["pass"]
            pa = g_counts["partial"]
            fa = g_counts["fail"]
            print(f"  Blind grade (GPT-5.4): pass={p}/{len(vals)} ({p/len(vals)*100:.1f}%), partial={pa}, fail={fa}")
        print(f"  Wall time (completed): median={w_med:.2f}s (95% CI {w_lo:.2f}-{w_hi:.2f}s), mean={statistics.mean(walls):.2f}s")
        print(f"  LLM cost  (completed): median=${c_med:.4f} (95% CI ${c_lo:.4f}-${c_hi:.4f}), mean=${statistics.mean(llm_costs):.4f}")
        if arm_name == "alexandria":
            creds = [r["credits"] for r in comp]
            std_allin = [r["llm_cost_usd"] + r["credits"] * STANDARD_ANNUAL_CREDIT_USD for r in comp]
            hob_allin = [r["llm_cost_usd"] + r["credits"] * HOBBY_MONTHLY_CREDIT_USD for r in comp]
            print(f"  Credits   (completed): median={statistics.median(creds):.1f}, mean={statistics.mean(creds):.1f}")
            print(f"  All-in Standard annual: median=${statistics.median(std_allin):.4f} | Hobby: median=${statistics.median(hob_allin):.4f}")
        else:
            acts = [r["total_actions"] for r in comp]
            print(f"  UI actions (completed): median={statistics.median(acts):.1f}, mean={statistics.mean(acts):.1f}")
        print()

    # Paired ratios on completed pairs
    comp_pairs = [tid for tid in sorted(task_ids) if alex[tid]["completed"] and gf[tid]["completed"]]
    wall_ratios = [gf[tid]["wall_s"] / alex[tid]["wall_s"] for tid in comp_pairs]
    cost_ratios_llm = [gf[tid]["llm_cost_usd"] / alex[tid]["llm_cost_usd"] for tid in comp_pairs if alex[tid]["llm_cost_usd"] > 0]
    cost_ratios_std = [
        gf[tid]["llm_cost_usd"] / (alex[tid]["llm_cost_usd"] + alex[tid]["credits"] * STANDARD_ANNUAL_CREDIT_USD)
        for tid in comp_pairs
    ]
    wr_med, wr_lo, wr_hi = bootstrap_median_ci(wall_ratios)
    cr_med, cr_lo, cr_hi = bootstrap_median_ci(cost_ratios_std)
    print(f"=== Paired Comparison (completed pairs, n={len(comp_pairs)}) ===")
    print(f"  Wall speedup (Chrome / Alexandria): paired median = {wr_med:.2f}x (95% CI {wr_lo:.2f}x-{wr_hi:.2f}x), mean = {statistics.mean(wall_ratios):.2f}x")
    print(f"  Cost ratio (Chrome LLM / Alex all-in Standard): paired median = {cr_med:.2f}x (95% CI {cr_lo:.2f}x-{cr_hi:.2f}x)")
    print(f"  Cost ratio (Chrome LLM / Alex LLM only):        paired median = {statistics.median(cost_ratios_llm):.2f}x")

    if grade_map:
        pass_pairs = [
            tid for tid in comp_pairs
            if grade_map.get((tid, "alexandria"), {}).get("verdict") == "pass"
            and grade_map.get((tid, "browser_google_flights"), {}).get("verdict") == "pass"
        ]
        if pass_pairs:
            p_ratios = [gf[tid]["wall_s"] / alex[tid]["wall_s"] for tid in pass_pairs]
            pm, plo, phi = bootstrap_median_ci(p_ratios)
            print(f"  Wall speedup (both-PASS pairs, n={len(pass_pairs)}): paired median = {pm:.2f}x (95% CI {plo:.2f}x-{phi:.2f}x)")
    print()

    # Per-category paired medians on completed pairs only
    print("=== Category Breakdown (paired medians on completed pairs) ===")
    slices = sorted({t["slice"] for t in tasks})
    for sl in slices:
        s_tids = [t["id"] for t in tasks if t["slice"] == sl]
        s_comp = [tid for tid in s_tids if alex[tid]["completed"] and gf[tid]["completed"]]
        a_med = statistics.median([alex[tid]["wall_s"] for tid in s_comp])
        g_med = statistics.median([gf[tid]["wall_s"] for tid in s_comp])
        p_med = statistics.median([gf[tid]["wall_s"] / alex[tid]["wall_s"] for tid in s_comp])
        a_pass = sum(1 for tid in s_tids if grade_map.get((tid, "alexandria"), {}).get("verdict") == "pass")
        g_pass = sum(1 for tid in s_tids if grade_map.get((tid, "browser_google_flights"), {}).get("verdict") == "pass")
        print(f"  {sl:20s} n_pair={len(s_comp):2d}/10 | Alex={a_med:5.1f}s | Chrome={g_med:5.1f}s | paired={p_med:4.2f}x | pass: Alex {a_pass}/10, Chrome {g_pass}/10")

    return 0


if __name__ == "__main__":
    sys.exit(main())
