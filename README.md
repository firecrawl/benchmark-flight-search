# benchmark-flight-search

Standalone 60-task flight search benchmark comparing an AI agent using [Firecrawl Alexandria](https://alexandria.firecrawl.dev) against real local Chrome sessions on Google Flights and Expedia.

- **Web page:** [alexandria.firecrawl.dev/benchmarks/flight-search](https://alexandria.firecrawl.dev/benchmarks/flight-search)
- **Run date:** December 10, 2026
- **Model:** `claude-sonnet-5-5` (identical across all arms)
- **Dataset:** 60 real-world travel prompts (`tasks.json`, `prompts.csv`), 139 runs (`results/run_60.jsonl`)

## Results

| Arm | Tasks | Completed | Median wall time | Mean wall time | Est. human p50 | Paired speedup vs human | Avg cost / task |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Firecrawl Alexandria** | 60 | 60/60 (100%) | **15.0s** | 17.4s | 15.0s (actual) | 1.0x | **~$0.09 all-in** ($0.07 LLM + 20.1 cr) |
| **Google Flights (local Chrome)** | 60 | 57/60 (95%) | 52.8s | 62.8s | 68.8s | **4.3x** (5.5x mean) | $0.73+ (LLM only, excl. infra) |
| **Expedia (local Chrome)** | 19 (subset) | 17/19 (89%) | 60.5s | 68.6s | 65.8s | **4.9x** (4.9x mean) | $0.57+ (LLM only, excl. infra) |

### By category (10 prompts each)

| Category | Alexandria p50 | Google Flights est. human p50 | Speedup vs human | Expedia est. human p50 (subset) |
| --- | ---: | ---: | ---: | ---: |
| `family_bags` | 13.6s (10/10) | 114.0s (Chrome 91.7s, 9/10) | **8.4x** | 73.0s (2/3) |
| `flexible_deals` | 10.8s (10/10) | 66.8s (Chrome 47.2s, 10/10) | **6.2x** | 59.7s (3/3) |
| `loyalty_constraints` | 13.5s (10/10) | 66.1s (Chrome 48.3s, 10/10) | **4.9x** | 63.5s (3/3) |
| `vague_natural` | 13.6s (10/10) | 50.1s (Chrome 35.3s, 10/10) | **3.7x** | 58.8s (3/3) |
| `trip_bundles` | 21.7s (10/10) | 71.8s (Chrome 64.3s, 10/10) | **3.3x** | 65.8s (3/3) |
| `edge_cases` | 17.0s (10/10) | 55.9s (Chrome 39.3s, 8/10) | **3.3x** | 98.9s (3/4) |

## Verify stored results

No API keys required:

```bash
python3 verify.py
```

`verify.py` cross-checks every row in `prompts.csv` against `results/run_60.jsonl` and reproduces every table above.

## Re-run the benchmark

Requires Python 3.11+, Google Chrome, `ffmpeg` (for video capture), `ANTHROPIC_API_KEY`, and `FIRECRAWL_API_KEY`:

```bash
uv sync
uv run python runner.py --tasks-file tasks.json --out results/rerun.jsonl --workers 3
```

## Method and caveats

- **Local Chrome over CDP:** Browser arms run in isolated local Chrome profiles over a residential IP, starting already loaded on Google Flights (USD, English) or Expedia so browser startup time is excluded. Zero CAPTCHAs occurred across all 79 browser runs. Skyscanner triggered PerimeterX immediately on a fresh profile in pre-run testing and was omitted.
- **Organic tool selection:** The Alexandria arm had general Firecrawl web search available alongside Alexandria travel tools and selected Alexandria on 60/60 prompts without prompt hints.
- **Human time model:** `est_human_s = exec_s + 5 * navigations + 2 * ui_actions + 12`, summing measured browser page-load and action time with conservative reading and clicking cadence. These are estimates derived from recorded Chrome sessions, not timed human trials.
- **Cost basis:** Alexandria averaged $0.07/task in LLM tokens ($0.06 median) plus 20.1 Firecrawl credits (~$0.017 on Standard annual at $83/100K, ~$0.020 on Standard monthly at $99/100K, or $0.06 to $0.08 on Hobby 5K). Browser totals reflect LLM tokens only and exclude cloud browser and residential proxy hosting.
- **Inventory scope:** Alexandria's multi-carrier flight provider (`flights-google-com`) queries Google Flights directly, so this benchmark measures workflow speed, completion, and cost rather than broader flight inventory than Google Flights. Live fares change continuously and have no static ground truth.

## Sample recordings

Three real-time Chrome DevTools Protocol screencasts are included in `videos/`:
- `videos/nyc-europe-3dest.mp4` (`t16_nyc_europe_3dest`: Alexandria 9.2s vs 121s Chrome / 133s est. human)
- `videos/sfo-ord-bags.mp4` (`t22_sfo_ord_bags`: Alexandria 11.1s vs 118s Chrome / 154s est. human)
- `videos/sfo-nyc-bundle.mp4` (`t41_bundle_sfo_nyc_1200`: Alexandria 21.6s vs 71s Chrome / 87s est. human)
