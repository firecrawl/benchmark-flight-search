# Flight Search Benchmark: Firecrawl Alexandria vs. Chrome Browser Agent

Reproducible 60-task benchmark comparing **Firecrawl Alexandria** (structured live travel data APIs) against a **real Chrome browser agent over CDP** starting on Google Flights, both driven by `claude-sonnet-5-5` with Anthropic prompt caching enabled and executed back-to-back from a US IP (`US/NY/New York`, USD, `en-US`, alternating arm order per task).

Every answer from both arms is graded **blind** (arm metadata stripped, randomized order) by an independent cross-provider judge (`gpt-5.4`) against all explicit prompt constraints.

## Headline Results (60 Tasks, 120 Runs, 2026-12-14)

| Metric | Firecrawl Alexandria | Chrome (Google Flights) | Paired Comparison (n = 48) |
| --- | ---: | ---: | ---: |
| **Completed (non-empty)** | 60 / 60 (100.0%) | 48 / 60 (80.0%) | 0 harness crashes; 12 Chrome max-turn failures |
| **Blind GPT-5.4 strict `pass`** | 22 / 60 (36.7%) | 16 / 60 (26.7%) | +10.0 pp strict constraint accuracy |
| **Blind GPT-5.4 `pass` + `partial`** | 60 / 60 (100.0%) | 48 / 60 (80.0%) | 0 failed Alexandria runs |
| **Median wall time (completed)** | **15.05s** (95% CI 14.1–17.1s) | **61.58s** (95% CI 41.1–83.2s) | **3.65x faster** (95% CI 2.83x–4.54x) |
| **Median wall time (both-PASS, n = 11)** | — | — | **6.74x faster** (95% CI 2.39x–8.07x) |
| **Median LLM cost (cached)** | **$0.055** (95% CI $0.042–$0.066) | **$0.231** (95% CI $0.122–$0.352) | **3.25x cheaper** (LLM only) |
| **Median all-in cost (Standard annual)** | **$0.075** ($0.055 LLM + 20 cr) | **$0.231** (LLM only) | **2.46x cheaper** (95% CI 1.79x–3.23x) |
| **Median all-in cost (Hobby plan)** | **$0.177** ($0.055 LLM + 20 cr) | **$0.231** (LLM only) | 1.3x cheaper on Hobby |

- **Price agreement on pure-flight tasks:** 36 / 38 completed pure-flight pairs (94.7%) matched within $25 (39 / 48 = 81.2% including hotel+flight bundles, where Booking.com and Google Hotels carry different hotel inventory).
- **Zero BRL / non-US currency leaks** across all 120 runs.
- **Excluded OTAs:** Expedia and Skyscanner served bot challenges (`"Show us your human side..."` / PerimeterX) immediately on fresh datacenter profiles. `runner.py` still supports `--arm browser_expedia` for users running from a US residential IP.

## Category Breakdown (Paired Medians on Completed Pairs)

| Category | Completed Pairs | Alexandria Median | Chrome Median | Paired Speedup | Strict Pass (Alex / Chrome) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Family & Bags (`family_bags`) | 6 / 10 | 15.3s | 112.2s | **6.88x** | 4 / 10 vs 3 / 10 |
| Loyalty & Constraints (`loyalty_constraints`) | 8 / 10 | 14.3s | 80.6s | **4.96x** | 6 / 10 vs 4 / 10 |
| Trip Bundles (`trip_bundles`) | 10 / 10 | 18.5s | 73.3s | **3.79x** | 0 / 10 vs 0 / 10 |
| Flexible Deals (`flexible_deals`) | 9 / 10 | 12.0s | 41.0s | **2.92x** | 3 / 10 vs 4 / 10 |
| Natural Language (`vague_natural`) | 9 / 10 | 14.1s | 36.6s | **2.60x** | 5 / 10 vs 4 / 10 |
| Edge Cases (`edge_cases`) | 6 / 10 | 15.4s | 24.9s | **1.67x** | 4 / 10 vs 1 / 10 |

## Repository Layout

- `tasks.json` — All 60 prompts across 6 categories (10 tasks each).
- `prompts.csv` — Flat CSV export of all 60 prompts.
- `runner.py` — Complete reproducible harness for both arms (`alexandria`, `browser_google_flights`, and optional `browser_expedia`), including exact system prompts, tool schemas, Anthropic prompt caching, Chrome CDP control, and ffmpeg screencast recording.
- `grade.py` — Blind cross-provider constraint grader (`gpt-5.4`).
- `verify.py` — Zero-dependency script that verifies provenance, timestamps, US geolocation, zero BRL leaks, and reproduces every table and 95% bootstrap CI above.
- `results/run_60.jsonl` — All 120 timestamped run rows with full token counts, cache hits, tool/action counts, and raw answers.
- `results/grades.jsonl` — All 120 blind `gpt-5.4` constraint verdicts and rationales.
- `videos/` — 3 real-time Chrome CDP screencasts from both-PASS, exact-dollar-matching runs (`t16_nyc_europe_3dest`, `t29_atl_las_bags`, `t31_star_sea_fra_no_ord`).
- `MANIFEST.sha256` — SHA-256 checksums for every repository artifact.

## Verify Stored Results (No API Keys Required)

```bash
python3 verify.py
sha256sum -c MANIFEST.sha256
```

## Re-run the Benchmark

Requires Python 3.11+, Google Chrome / Chromium, `ffmpeg` (only if `--record-videos` is passed), `ANTHROPIC_API_KEY`, `FIRECRAWL_API_KEY`, and `OPENAI_API_KEY` (for `grade.py`).

```bash
uv pip install anthropic httpx playwright openai
python3 runner.py --arm all --workers 4 --record-videos
python3 grade.py
python3 verify.py
```

## Methodology Notes & Limitations

- Both arms run the same model (`claude-sonnet-5-5`) with Anthropic ephemeral prompt caching enabled on system prompts, tool definitions, and conversation prefixes.
- Tasks run back-to-back across arms in alternating order (even tasks run Alexandria first; odd tasks run Chrome first) to minimize fare drift.
- Alexandria uses parallel structured tool calls (`ThreadPoolExecutor(max_workers=6)`) across `flights-google-com` (`limit=20`), `alaskaair-com`, `booking-com`, `airbnb-com`, `travel-state-gov`, and Firecrawl `web_search`. The Chrome arm controls a single browser tab via DOM snapshots + screenshots (no parallel browser tabs).
- Both arms receive high `partial` rates under strict `gpt-5.4` grading (especially on `trip_bundles`, 0/10 strict pass for both arms) primarily because Google Flights outbound search screens show round-trip "from" prices before return-leg selection, and hotel listings often omit final taxes/fees until checkout.
- No human timing trial was conducted; all headline speedups are measured agent-vs-agent wall times.

## License

MIT
