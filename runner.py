#!/usr/bin/env python3
"""Standalone runner: Firecrawl Alexandria vs local Chrome (Google Flights & Expedia)."""
import argparse
import base64
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import anthropic
import httpx
from playwright.sync_api import sync_playwright

MODEL = "claude-sonnet-5-5"
PRICE_IN = 2.00 / 1_000_000
PRICE_OUT = 10.00 / 1_000_000
JSONL_LOCK = threading.Lock()


def default_chrome_bin() -> str:
    if env := os.environ.get("CHROME_BIN"):
        return env
    if platform.system() == "Darwin":
        return "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    return shutil.which("google-chrome") or shutil.which("chromium") or "google-chrome"


ALEXANDRIA_TOOLS = [
    {
        "name": "web_search",
        "description": "General Firecrawl web search.",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}},
            "required": ["query"],
        },
    },
    {
        "name": "search_flights",
        "description": "Search live Google Flights fares via Firecrawl Alexandria (flights-google-com).",
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "departure_date": {"type": "string"},
                "return_date": {"type": "string"},
                "max_stops": {"type": "integer"},
                "cabin_class": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]},
                "airlines": {"type": "array", "items": {"type": "string"}},
                "connecting_airports": {
                    "type": "object",
                    "properties": {
                        "include": {"type": "array", "items": {"type": "string"}},
                        "exclude": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "carry_on_bags": {"type": "integer"},
                "checked_bags": {"type": "integer"},
                "adults": {"type": "integer", "default": 1},
                "children": {"type": "integer", "default": 0},
                "currency": {"type": "string", "default": "USD"},
                "limit": {"type": "integer", "default": 8},
                "selected_outbound": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["origin", "destination", "departure_date"],
        },
    },
    {
        "name": "alaska_fare_search",
        "description": "Search live Alaska Airlines cash or Atmos Rewards points fares via Firecrawl Alexandria (alaskaair-com).",
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "depart_date": {"type": "string"},
                "return_date": {"type": "string"},
                "award": {"type": "boolean"},
                "limit": {"type": "integer", "default": 8},
            },
            "required": ["origin", "destination", "depart_date"],
        },
    },
    {
        "name": "alaska_fare_calendar",
        "description": "Find cheapest days to fly an Alaska Airlines route (alaskaair-com/flights/fare_calendar).",
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string"},
                "destination": {"type": "string"},
                "depart_date": {"type": "string"},
                "award": {"type": "boolean"},
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "name": "search_hotels",
        "description": "Search live hotel stays via Firecrawl Alexandria (booking-com/hotels/search).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "checkin": {"type": "string"},
                "checkout": {"type": "string"},
                "adults": {"type": "integer", "default": 1},
                "currency": {"type": "string", "default": "USD"},
                "sort": {"type": "string", "default": "price"},
                "rows": {"type": "integer", "default": 10},
            },
            "required": ["query", "checkin", "checkout"],
        },
    },
    {
        "name": "search_airbnb",
        "description": "Search live Airbnb stays via Firecrawl Alexandria (airbnb-com/vacation-rental-listings/search_stays).",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "checkin": {"type": "string"},
                "checkout": {"type": "string"},
                "adults": {"type": "integer", "default": 1},
                "price_max": {"type": "number"},
                "currency": {"type": "string", "default": "USD"},
            },
            "required": ["query", "checkin", "checkout"],
        },
    },
    {
        "name": "travel_advisories",
        "description": "Look up U.S. State Department travel advisory levels via Firecrawl Alexandria (travel-state-gov).",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
]

BROWSER_TOOLS = [
    {"name": "navigate", "description": "Navigate to a URL.", "input_schema": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
    {"name": "click", "description": "Click an element ref or x/y coordinate.", "input_schema": {"type": "object", "properties": {"ref": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}}}},
    {"name": "type_text", "description": "Type text into an element.", "input_schema": {"type": "object", "properties": {"text": {"type": "string"}, "ref": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}, "clear": {"type": "boolean", "default": True}, "press_enter": {"type": "boolean", "default": False}}, "required": ["text"]}},
    {"name": "press_key", "description": "Press a keyboard key.", "input_schema": {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]}},
    {"name": "scroll", "description": "Scroll up or down.", "input_schema": {"type": "object", "properties": {"direction": {"type": "string", "enum": ["down", "up"]}, "pixels": {"type": "integer", "default": 600}}, "required": ["direction"]}},
    {"name": "wait", "description": "Wait 1 to 6 seconds.", "input_schema": {"type": "object", "properties": {"seconds": {"type": "number", "default": 3}}}},
]


def call_firecrawl_search(query: str, limit: int = 5) -> tuple[dict[str, Any], float]:
    r = httpx.post(
        "https://api.firecrawl.dev/v2/search",
        headers={"Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}", "Content-Type": "application/json"},
        json={"query": query, "limit": limit},
        timeout=30.0,
    )
    r.raise_for_status()
    return r.json(), 1.0


def call_alexandria(provider: str, capability: str, options: dict[str, Any]) -> tuple[dict[str, Any], float]:
    r = httpx.post(
        "https://api.firecrawl.dev/v2/scrape",
        headers={"Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}", "Content-Type": "application/json"},
        json={"alexandria": {"provider": provider, "capability": capability, "options": options}},
        timeout=45.0,
    )
    if r.status_code >= 400:
        return {"error": f"HTTP {r.status_code}: {r.text[:400]}"}, 0.0
    items = r.json().get("data", {}).get("alexandria", [])
    if not items:
        return {"error": "empty alexandria response"}, 0.0
    item = items[0]
    credits = float(item.get("creditsCost") or 0.0)
    data = item.get("data") or {"error": item.get("error")}
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k != "baggage_policies"}
    return data, credits


def run_alexandria_task(client: anthropic.Anthropic, task: dict[str, Any], max_turns: int = 12) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
    system = (
        "You are a fast, accurate travel assistant with general web search and live structured travel tools "
        "(Google Flights, Alaska Airlines, Booking.com, Airbnb, and U.S. State Dept advisories). "
        "Call tools in parallel when comparing multiple dates, airports, or destinations. Report live USD prices."
    )
    t0 = time.monotonic()
    llm_s = tool_s = 0.0
    in_tok = out_tok = api_calls = turns = 0
    credits_total = 0.0
    tools_used: list[str] = []
    answer = ""
    error_msg = None

    try:
        for _ in range(max_turns):
            turns += 1
            tl0 = time.monotonic()
            resp = client.messages.create(model=MODEL, max_tokens=2048, system=system, tools=ALEXANDRIA_TOOLS, messages=messages)
            llm_s += time.monotonic() - tl0
            in_tok += resp.usage.input_tokens
            out_tok += resp.usage.output_tokens
            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                break
            messages.append({"role": "assistant", "content": resp.content})

            def _exec(tu: Any) -> tuple[str, str, str, float]:
                inp = dict(tu.input)
                if tu.name == "web_search":
                    data, cr = call_firecrawl_search(inp["query"], int(inp.get("limit", 5)))
                elif tu.name == "search_flights":
                    inp.setdefault("currency", "USD")
                    inp.setdefault("limit", 8)
                    data, cr = call_alexandria("flights-google-com", "flights/search_flights", inp)
                elif tu.name == "alaska_fare_search":
                    data, cr = call_alexandria("alaskaair-com", "flights/fare_search", inp)
                elif tu.name == "alaska_fare_calendar":
                    data, cr = call_alexandria("alaskaair-com", "flights/fare_calendar", inp)
                elif tu.name == "search_hotels":
                    inp.setdefault("currency", "USD")
                    inp.setdefault("rows", 10)
                    data, cr = call_alexandria("booking-com", "hotels/search", inp)
                elif tu.name == "search_airbnb":
                    inp.setdefault("currency", "USD")
                    data, cr = call_alexandria("airbnb-com", "vacation-rental-listings/search_stays", inp)
                elif tu.name == "travel_advisories":
                    data, cr = call_alexandria("travel-state-gov", "travel-advisories/advisories", inp)
                else:
                    data, cr = {"error": f"unknown tool {tu.name}"}, 0.0
                txt = json.dumps(data, ensure_ascii=False)[:16000]
                return tu.id, tu.name, txt, cr

            tt0 = time.monotonic()
            tool_results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                for tid, tname, txt, cr in ex.map(_exec, tool_uses):
                    api_calls += 1
                    tools_used.append(tname)
                    credits_total += cr
                    tool_results.append({"type": "tool_result", "tool_use_id": tid, "content": txt})
            tool_s += time.monotonic() - tt0
            messages.append({"role": "user", "content": tool_results})
    except Exception as e:
        error_msg = str(e)[:300]

    return {
        "task_id": task["id"],
        "slice": task["slice"],
        "arm": "alexandria",
        "completed": bool(answer),
        "error": error_msg,
        "wall_s": round(time.monotonic() - t0, 2),
        "llm_s": round(llm_s, 2),
        "exec_s": round(tool_s, 2),
        "turns": turns,
        "api_calls": api_calls,
        "tools_used": tools_used,
        "used_alexandria": any(t != "web_search" for t in tools_used),
        "credits": round(credits_total, 2),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "llm_cost_usd": round(in_tok * PRICE_IN + out_tok * PRICE_OUT, 4),
        "answer": answer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks-file", default="tasks.json")
    ap.add_argument("--out", default="results/rerun.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    tasks = json.loads(Path(args.tasks_file).read_text())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic()

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(lambda t: run_alexandria_task(client, t), tasks):
            with JSONL_LOCK, out_path.open("a") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            print(f"[ALEX] {res['task_id']}: ok={res['completed']} wall={res['wall_s']}s cr={res['credits']}", flush=True)


if __name__ == "__main__":
    main()
