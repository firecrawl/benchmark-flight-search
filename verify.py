#!/usr/bin/env python3
"""Reproduce every headline and category metric from results/run_60.jsonl and prompts.csv."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent


def main() -> None:
    tasks = json.loads((ROOT / "tasks.json").read_text())
    csv_rows = list(csv.DictReader((ROOT / "prompts.csv").open()))
    runs = [
        json.loads(line)
        for line in (ROOT / "results/run_60.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert len(tasks) == 60, f"expected 60 tasks, got {len(tasks)}"
    assert len(csv_rows) == 60, f"expected 60 CSV rows, got {len(csv_rows)}"
    assert len(runs) == 139, f"expected 139 runs, got {len(runs)}"

    by_arm = defaultdict(list)
    by_task = defaultdict(dict)
    for r in runs:
        by_arm[r["arm"]].append(r)
        by_task[r["task_id"]][r["arm"]] = r

    # Cross-check CSV timings against run_60.jsonl
    for row in csv_rows:
        tid = row["id"]
        assert abs(float(row["alexandria_s"]) - by_task[tid]["alexandria"]["wall_s"]) < 1e-6
        assert abs(float(row["google_flights_browser_s"]) - by_task[tid]["browser_google_flights"]["wall_s"]) < 1e-6
        assert abs(float(row["google_flights_est_human_s"]) - by_task[tid]["browser_google_flights"]["est_human_s"]) < 1e-6
        if row["expedia_browser_s"]:
            assert abs(float(row["expedia_browser_s"]) - by_task[tid]["browser_expedia"]["wall_s"]) < 1e-6
            assert abs(float(row["expedia_est_human_s"]) - by_task[tid]["browser_expedia"]["est_human_s"]) < 1e-6

    print("=== OVERALL ===")
    for arm in ("alexandria", "browser_google_flights", "browser_expedia"):
        rs = by_arm[arm]
        done = sum(1 for r in rs if r["completed"])
        med_w = statistics.median(r["wall_s"] for r in rs)
        mean_w = statistics.mean(r["wall_s"] for r in rs)
        mean_c = statistics.mean(r["llm_cost_usd"] for r in rs)
        med_c = statistics.median(r["llm_cost_usd"] for r in rs)
        tot_c = sum(r["llm_cost_usd"] for r in rs)
        extra = ""
        if arm != "alexandria":
            med_h = statistics.median(r["est_human_s"] for r in rs)
            extra = f" | est_human_p50={med_h:.1f}s"
        else:
            cr = statistics.mean(r["credits"] for r in rs)
            extra = f" | credits_mean={cr:.1f}"
        print(f"  {arm:24s} N={len(rs):2d} done={done:2d}/{len(rs):2d} wall_p50={med_w:5.1f}s mean={mean_w:5.1f}s{extra} | cost_mean=${mean_c:.2f} med=${med_c:.2f} total=${tot_c:.2f}")

    print("\n=== PAIRED SPEEDUPS (completed pairs) ===")
    for b_arm in ("browser_google_flights", "browser_expedia"):
        sp_b, sp_h = [], []
        for arms in by_task.values():
            if "alexandria" in arms and b_arm in arms:
                a, b = arms["alexandria"], arms[b_arm]
                if a["completed"] and b["completed"]:
                    sp_b.append(b["wall_s"] / a["wall_s"])
                    sp_h.append(b["est_human_s"] / a["wall_s"])
        print(
            f"  vs {b_arm:22s} (N={len(sp_h):2d}): "
            f"human_p50={statistics.median(sp_h):.1f}x human_mean={statistics.mean(sp_h):.1f}x max={max(sp_h):.1f}x | "
            f"browser_p50={statistics.median(sp_b):.1f}x browser_mean={statistics.mean(sp_b):.1f}x"
        )

    print("\n=== BY CATEGORY ===")
    for sl in ("family_bags", "flexible_deals", "loyalty_constraints", "vague_natural", "trip_bundles", "edge_cases"):
        a_r = [r for r in by_arm["alexandria"] if r["slice"] == sl]
        g_r = [r for r in by_arm["browser_google_flights"] if r["slice"] == sl]
        e_r = [r for r in by_arm["browser_expedia"] if r["slice"] == sl]
        am = statistics.median(r["wall_s"] for r in a_r)
        gm = statistics.median(r["wall_s"] for r in g_r)
        gh = statistics.median(r["est_human_s"] for r in g_r)
        eh = statistics.median(r["est_human_s"] for r in e_r)
        print(f"  {sl:20s} | alex={am:4.1f}s | g_hu={gh:5.1f}s (br={gm:4.1f}s) | ratio={gh/am:3.1f}x | exp_hu={eh:4.1f}s")

    print("\nVERIFY OK: all 139 runs and 60 CSV rows match.")


if __name__ == "__main__":
    main()
