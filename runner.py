#!/usr/bin/env python3
"""60-task Alexandria vs Local Chrome (Google Flights) Flight-Search Benchmark.

Runs both arms back-to-back per task (alternating order to avoid time-order bias)
with identical model (claude-sonnet-5-5), Anthropic prompt caching enabled on both
arms, UTC timestamps, US geolocation metadata, structured failure classification,
and CDP screencast recording for browser runs.

Requirements:
  - Python 3.11+, anthropic, httpx, playwright
  - Google Chrome / Chromium and ffmpeg (for browser arms)
  - Environment variables: ANTHROPIC_API_KEY, FIRECRAWL_API_KEY
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
import httpx
from playwright.sync_api import sync_playwright

MODEL = "claude-sonnet-5-5"
HARNESS_VERSION = "2.0.0"

# Claude Sonnet 5.5 API pricing (USD per token)
PRICE_IN = 2.00 / 1_000_000
PRICE_CACHE_WRITE = 2.50 / 1_000_000
PRICE_CACHE_READ = 0.20 / 1_000_000
PRICE_OUT = 10.00 / 1_000_000

REPO_DIR = Path(__file__).resolve().parent
JSONL_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def detect_chrome_bin() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and Path(env_bin).exists():
        return env_bin
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/local/bin/google-chrome",
        "/usr/bin/google-chrome",
        "/usr/local/bin/chromium",
        "/usr/bin/chromium",
        "/usr/bin/chromium-browser",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    found = shutil.which("google-chrome") or shutil.which("chromium")
    if found:
        return found
    raise FileNotFoundError("Chrome/Chromium binary not found. Set CHROME_BIN.")


def detect_ip_geo() -> dict[str, str]:
    """Fetch coarse geolocation (country/region/city only; no IP stored)."""
    try:
        with urllib.request.urlopen("http://ip-api.com/json/", timeout=5) as r:
            d = json.loads(r.read().decode())
            if d.get("status") == "success":
                return {
                    "ip_country": str(d.get("countryCode") or ""),
                    "ip_region": str(d.get("region") or ""),
                    "ip_city": str(d.get("city") or ""),
                }
    except Exception:
        pass
    return {"ip_country": "unknown", "ip_region": "unknown", "ip_city": "unknown"}


def calc_llm_cost(in_tok: int, cache_write: int, cache_read: int, out_tok: int) -> float:
    return round(
        in_tok * PRICE_IN
        + cache_write * PRICE_CACHE_WRITE
        + cache_read * PRICE_CACHE_READ
        + out_tok * PRICE_OUT,
        4,
    )


# ---------------- Alexandria + Web Search tools ----------------

ALEXANDRIA_SYSTEM = (
    "You are a travel research assistant with access to general web search and structured travel data tools. "
    "Use the available tools to find live USD prices and answer every constraint in the user's request. "
    "Call tools in parallel when comparing multiple dates, airports, destinations, or flight+stay combinations. "
    "Match the exact passenger count (adults and children) requested by the user for both flights and hotels. "
    "Only report live prices you actually observed in tool outputs; never estimate or invent fares. "
    "If a constraint cannot be priced live, state that clearly. "
    "Keep your final answer concise and clearly structured."
)

ALEXANDRIA_TOOLS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "General web search for travel advisories, policies, or web information.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "search_flights",
        "description": (
            "Search live Google Flights fares via Firecrawl Alexandria (flights-google-com). "
            "Supports one-way or round-trip searches, airline/alliance filters, max_stops, "
            "connecting_airports {include, exclude}, cabin_class, adults/children, and carry_on_bags/checked_bags. "
            "Call multiple times in parallel for multiple dates or airports."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "origin": {"type": "string", "description": "3-letter IATA airport code (e.g. JFK)"},
                "destination": {"type": "string", "description": "3-letter IATA airport code (e.g. MIA)"},
                "departure_date": {"type": "string", "description": "YYYY-MM-DD"},
                "return_date": {"type": "string", "description": "YYYY-MM-DD for round-trip"},
                "max_stops": {"type": "integer", "description": "0 for nonstop, 1 for max 1 stop"},
                "cabin_class": {"type": "string", "enum": ["economy", "premium_economy", "business", "first"]},
                "airlines": {"type": "array", "items": {"type": "string"}, "description": "IATA codes (UA, DL) or STAR_ALLIANCE, ONEWORLD, SKYTEAM"},
                "connecting_airports": {
                    "type": "object",
                    "properties": {
                        "include": {"type": "array", "items": {"type": "string"}},
                        "exclude": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "carry_on_bags": {"type": "integer", "description": "0 or 1"},
                "checked_bags": {"type": "integer", "description": "0 or 1"},
                "adults": {"type": "integer", "default": 1},
                "children": {"type": "integer", "default": 0},
                "currency": {"type": "string", "default": "USD"},
                "limit": {"type": "integer", "default": 20},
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
                "depart_date": {"type": "string", "description": "YYYY-MM-DD"},
                "return_date": {"type": "string", "description": "YYYY-MM-DD"},
                "award": {"type": "boolean", "description": "true to price in Atmos Rewards points"},
                "limit": {"type": "integer", "default": 15},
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
                "depart_date": {"type": "string", "description": "YYYY-MM-DD"},
                "award": {"type": "boolean"},
            },
            "required": ["origin", "destination"],
        },
    },
    {
        "name": "search_hotels",
        "description": "Search live hotel stays and total stay prices via Firecrawl Alexandria (booking-com/hotels/search). Always set adults to match the exact number of adults requested.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "City, neighborhood, or landmark (e.g. 'Manhattan, New York')"},
                "checkin": {"type": "string", "description": "YYYY-MM-DD"},
                "checkout": {"type": "string", "description": "YYYY-MM-DD"},
                "adults": {"type": "integer", "default": 1},
                "currency": {"type": "string", "default": "USD"},
                "rows": {"type": "integer", "default": 15},
            },
            "required": ["query", "checkin", "checkout"],
        },
    },
    {
        "name": "search_airbnb",
        "description": "Search live Airbnb stays via Firecrawl Alexandria (airbnb-com/vacation-rental-listings/search_stays). Always set adults to match the exact number of adults requested.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "checkin": {"type": "string", "description": "YYYY-MM-DD"},
                "checkout": {"type": "string", "description": "YYYY-MM-DD"},
                "adults": {"type": "integer", "default": 1},
                "currency": {"type": "string", "default": "USD"},
            },
            "required": ["query", "checkin", "checkout"],
        },
    },
    {
        "name": "travel_advisories",
        "description": "Get official U.S. State Department travel advisories via Firecrawl Alexandria (travel-state-gov/travel-advisories/advisories).",
        "input_schema": {
            "type": "object",
            "properties": {
                "country": {"type": "string", "description": "Country name (e.g. Mexico, Japan, Colombia)"},
            },
            "required": ["country"],
        },
        "cache_control": {"type": "ephemeral"},
    },
]


def call_firecrawl_search(query: str, limit: int = 5) -> tuple[dict[str, Any], float]:
    r = httpx.post(
        "https://api.firecrawl.dev/v2/search",
        headers={
            "Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={"query": query, "limit": limit},
        timeout=30.0,
    )
    r.raise_for_status()
    return r.json(), 1.0


def call_alexandria(provider: str, capability: str, options: dict[str, Any]) -> tuple[dict[str, Any], float]:
    r = httpx.post(
        "https://api.firecrawl.dev/v2/scrape",
        headers={
            "Authorization": f"Bearer {os.environ['FIRECRAWL_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={"alexandria": {"provider": provider, "capability": capability, "options": options}},
        timeout=45.0,
    )
    if r.status_code >= 400:
        return {"error": f"HTTP {r.status_code}: {r.text[:400]}"}, 0.0
    body = r.json()
    items = body.get("data", {}).get("alexandria", [])
    if not items:
        return {"error": "empty alexandria response"}, 0.0
    item = items[0]
    credits = float(item.get("creditsCost") or 0.0)
    data = item.get("data") or {"error": item.get("error")}
    if isinstance(data, dict):
        data = {k: v for k, v in data.items() if k != "baggage_policies"}
    return data, credits


def with_message_cache(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach an ephemeral cache breakpoint to the last user message without mutating originals."""
    out = []
    for i, m in enumerate(messages):
        if i == len(messages) - 1 and m.get("role") == "user":
            content = m["content"]
            if isinstance(content, str):
                out.append({"role": "user", "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]})
            elif isinstance(content, list) and content:
                cloned = [dict(p) if isinstance(p, dict) else p for p in content]
                if isinstance(cloned[-1], dict):
                    cloned[-1]["cache_control"] = {"type": "ephemeral"}
                out.append({"role": "user", "content": cloned})
            else:
                out.append(m)
        else:
            out.append(m)
    return out


def run_alexandria_task(
    client: anthropic.Anthropic,
    task: dict[str, Any],
    run_id: str,
    geo: dict[str, str],
    max_turns: int = 12,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [{"role": "user", "content": task["prompt"]}]
    started_at = utc_now()
    t0 = time.monotonic()
    llm_s = 0.0
    tool_s = 0.0
    in_tok = 0
    cache_write = 0
    cache_read = 0
    out_tok = 0
    api_calls = 0
    tool_names_used: list[str] = []
    tool_errors = 0
    credits_total = 0.0
    turns = 0
    answer = ""
    error_msg = None

    try:
        for _ in range(max_turns):
            turns += 1
            tl0 = time.monotonic()
            resp = client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=[{"type": "text", "text": ALEXANDRIA_SYSTEM, "cache_control": {"type": "ephemeral"}}],
                tools=ALEXANDRIA_TOOLS,
                messages=with_message_cache(messages),
            )
            llm_s += time.monotonic() - tl0
            in_tok += resp.usage.input_tokens
            cache_write += getattr(resp.usage, "cache_creation_input_tokens", 0) or 0
            cache_read += getattr(resp.usage, "cache_read_input_tokens", 0) or 0
            out_tok += resp.usage.output_tokens

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                break

            messages.append({"role": "assistant", "content": resp.content})

            def _exec_one(tu: Any) -> tuple[str, str, str, float, bool]:
                inp = dict(tu.input)
                had_err = False
                try:
                    if tu.name == "web_search":
                        data, cr = call_firecrawl_search(inp["query"], int(inp.get("limit", 5)))
                    elif tu.name == "search_flights":
                        inp.setdefault("currency", "USD")
                        inp.setdefault("limit", 20)
                        data, cr = call_alexandria("flights-google-com", "flights/search_flights", inp)
                    elif tu.name == "alaska_fare_search":
                        inp.setdefault("limit", 15)
                        data, cr = call_alexandria("alaskaair-com", "flights/fare_search", inp)
                    elif tu.name == "alaska_fare_calendar":
                        data, cr = call_alexandria("alaskaair-com", "flights/fare_calendar", inp)
                    elif tu.name == "search_hotels":
                        inp.setdefault("currency", "USD")
                        inp.setdefault("adults", 1)
                        inp.setdefault("rows", 15)
                        data, cr = call_alexandria("booking-com", "hotels/search", inp)
                    elif tu.name == "search_airbnb":
                        inp.setdefault("currency", "USD")
                        inp.setdefault("adults", 1)
                        data, cr = call_alexandria("airbnb-com", "vacation-rental-listings/search_stays", inp)
                    elif tu.name == "travel_advisories":
                        data, cr = call_alexandria("travel-state-gov", "travel-advisories/advisories", inp)
                    else:
                        data, cr = {"error": f"unknown tool {tu.name}"}, 0.0
                        had_err = True
                except Exception as e:
                    data, cr = {"error": str(e)[:300]}, 0.0
                    had_err = True
                if isinstance(data, dict) and data.get("error"):
                    had_err = True
                txt = json.dumps(data, ensure_ascii=False)
                if len(txt) > 18000:
                    txt = txt[:18000] + "...[truncated]"
                return tu.id, tu.name, txt, cr, had_err

            tt0 = time.monotonic()
            tool_results = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(_exec_one, tu) for tu in tool_uses]
                for f in futs:
                    tid, tname, txt, cr, had_err = f.result()
                    api_calls += 1
                    tool_names_used.append(tname)
                    credits_total += cr
                    if had_err:
                        tool_errors += 1
                    tool_results.append({"type": "tool_result", "tool_use_id": tid, "content": txt})
            tool_s += time.monotonic() - tt0
            messages.append({"role": "user", "content": tool_results})
    except Exception as e:
        error_msg = str(e)[:300]

    wall_s = time.monotonic() - t0
    finished_at = utc_now()
    failure_class = "none"
    if error_msg:
        failure_class = "harness"
    elif not answer:
        failure_class = "agent"

    return {
        "run_id": run_id,
        "harness_version": HARNESS_VERSION,
        "model": MODEL,
        "started_at": started_at,
        "finished_at": finished_at,
        "currency": "USD",
        **geo,
        "task_id": task["id"],
        "slice": task["slice"],
        "arm": "alexandria",
        "completed": bool(answer),
        "blocked": False,
        "failure_class": failure_class,
        "error": error_msg,
        "wall_s": round(wall_s, 2),
        "llm_s": round(llm_s, 2),
        "exec_s": round(tool_s, 2),
        "turns": turns,
        "api_calls": api_calls,
        "tool_errors": tool_errors,
        "tools_used": tool_names_used,
        "used_alexandria": any(t != "web_search" for t in tool_names_used),
        "credits": round(credits_total, 2),
        "input_tokens": in_tok,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cache_read,
        "output_tokens": out_tok,
        "llm_cost_usd": calc_llm_cost(in_tok, cache_write, cache_read, out_tok),
        "answer": answer,
    }


# ---------------- Browser tools + CDP Screencast ----------------

BROWSER_TOOLS: list[dict[str, Any]] = [
    {
        "name": "navigate",
        "description": "Navigate the browser to a URL and wait for the page to settle. For Google Flights/Hotels, include &curr=USD&hl=en&gl=us so prices are in USD.",
        "input_schema": {
            "type": "object",
            "properties": {"url": {"type": "string"}},
            "required": ["url"],
        },
    },
    {
        "name": "click",
        "description": "Click an element by its ref id (e.g. 'e12') or x/y viewport coordinates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
        },
    },
    {
        "name": "type_text",
        "description": "Type text into an element (click ref or x/y first if provided, optionally clear, optionally press Enter).",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "ref": {"type": "string"},
                "x": {"type": "number"},
                "y": {"type": "number"},
                "clear": {"type": "boolean", "default": True},
                "press_enter": {"type": "boolean", "default": False},
            },
            "required": ["text"],
        },
    },
    {
        "name": "press_key",
        "description": "Press a keyboard key (e.g. Enter, Escape, Tab, ArrowDown, Backspace).",
        "input_schema": {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
        },
    },
    {
        "name": "scroll",
        "description": "Scroll the page up or down.",
        "input_schema": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["down", "up"]},
                "pixels": {"type": "integer", "default": 600},
            },
            "required": ["direction"],
        },
    },
    {
        "name": "wait",
        "description": "Wait 1 to 6 seconds for results to finish loading.",
        "input_schema": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "default": 3}},
        },
        "cache_control": {"type": "ephemeral"},
    },
]

BOT_BLOCK_PHRASES = [
    "verify you are human",
    "show us your human side",
    "press & hold",
    "captcha",
    "unusual traffic",
    "access denied",
    "looks like we hit some turbulence",
    "bot or not",
]

EXTRACT_INTERACTIVE_JS = r"""() => {
  const els = [];
  const seen = new Set();
  const q = document.querySelectorAll('a, button, input, select, textarea, [role="button"], [role="combobox"], [role="option"], [role="tab"], [role="checkbox"], [role="menuitem"], [aria-label]');
  let idx = 1;
  for (const el of q) {
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4 || r.bottom < 0 || r.top > window.innerHeight + 50 || r.right < 0 || r.left > window.innerWidth) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none' || parseFloat(style.opacity) === 0) continue;
    const label = (el.getAttribute('aria-label') || el.innerText || el.getAttribute('placeholder') || el.getAttribute('value') || '').replace(/\s+/g, ' ').trim().slice(0, 70);
    if (!label && el.tagName !== 'INPUT') continue;
    const key = `${Math.round(r.x/8)}_${Math.round(r.y/8)}_${label}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const ref = `e${idx++}`;
    el.setAttribute('data-capy-ref', ref);
    els.push({
      ref,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute('role') || '',
      label,
      x: Math.round(r.x + r.width / 2),
      y: Math.round(r.y + r.height / 2),
    });
    if (els.length >= 85) break;
  }
  const text = (document.body ? document.body.innerText : '').replace(/\n{3,}/g, '\n\n').slice(0, 8000);
  return { url: location.href, title: document.title, els, text };
}"""


class ScreencastRecorder:
    def __init__(self, cdp_session: Any, tmp_dir: Path):
        self.cdp = cdp_session
        self.tmp_dir = tmp_dir
        self.frames: list[tuple[float, Path]] = []
        self.active = False

    def start(self) -> None:
        self.active = True
        self.cdp.on("Page.screencastFrame", self._on_frame)
        self.cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 70, "maxWidth": 1280, "maxHeight": 800, "everyNthFrame": 2},
        )

    def _on_frame(self, params: dict[str, Any]) -> None:
        if not self.active:
            return
        sid = params["sessionId"]
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": sid})
        except Exception:
            pass
        ts = time.monotonic()
        fpath = self.tmp_dir / f"f_{len(self.frames):05d}.jpg"
        fpath.write_bytes(base64.b64decode(params["data"]))
        self.frames.append((ts, fpath))

    def stop_and_encode(self, out_mp4: Path) -> bool:
        self.active = False
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        if len(self.frames) < 2:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            return False
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        concat = self.tmp_dir / "frames.txt"
        lines = []
        for i, (ts, fpath) in enumerate(self.frames):
            dur = (self.frames[i + 1][0] - ts) if i + 1 < len(self.frames) else 0.5
            dur = max(0.05, min(dur, 4.0))
            lines.append(f"file '{fpath}'\nduration {dur:.3f}\n")
        lines.append(f"file '{self.frames[-1][1]}'\n")
        concat.write_text("".join(lines))
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        res = subprocess.run(cmd, capture_output=True)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        return res.returncode == 0 and out_mp4.exists()


def observe_page(page: Any) -> tuple[str, str]:
    """Extract DOM interactive elements + JPEG screenshot with retry on navigation races."""
    last_err: Exception | None = None
    for _ in range(3):
        try:
            page.wait_for_load_state("domcontentloaded", timeout=10000)
            info = page.evaluate(EXTRACT_INTERACTIVE_JS)
            shot = page.screenshot(type="jpeg", quality=60)
            b64 = base64.b64encode(shot).decode()
            el_lines = [
                f"[{e['ref']}] {e['tag']}{('/' + e['role']) if e['role'] else ''} ({e['x']},{e['y']}): {e['label']}"
                for e in info["els"]
            ]
            obs_text = (
                f"URL: {info['url']}\nTITLE: {info['title']}\n\n"
                f"INTERACTIVE ELEMENTS:\n" + "\n".join(el_lines[:75]) + "\n\n"
                f"VISIBLE PAGE TEXT:\n{info['text'][:6000]}"
            )
            return obs_text, b64
        except Exception as e:
            last_err = e
            try:
                page.wait_for_timeout(1500)
            except Exception:
                time.sleep(1.5)
    raise RuntimeError(f"observe_page failed after 3 tries: {last_err}")


def launch_chrome(port: int, profile_dir: Path) -> subprocess.Popen[bytes]:
    chrome_bin = detect_chrome_bin()
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome_bin,
        f"--remote-debugging-port={port}",
        f"--user-data-dir={profile_dir}",
        "--no-first-run",
        "--no-default-browser-check",
        "--window-size=1280,800",
        "--lang=en-US",
    ]
    if platform.system() == "Linux":
        cmd.extend(["--no-sandbox", "--disable-dev-shm-usage"])
    cmd.append("about:blank")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.4)
    proc.kill()
    raise RuntimeError(f"Chrome CDP failed to start on port {port}")


def run_browser_task(
    client: anthropic.Anthropic,
    ctx: Any,
    task: dict[str, Any],
    site: str,
    start_url: str,
    run_id: str,
    geo: dict[str, str],
    video_dir: Path | None = None,
    max_turns: int = 24,
) -> dict[str, Any]:
    page = ctx.new_page()
    page.set_viewport_size({"width": 1280, "height": 800})
    page.goto(start_url, wait_until="domcontentloaded", timeout=30000)
    page.wait_for_timeout(2500)

    recorder: ScreencastRecorder | None = None
    if video_dir is not None:
        cdp = ctx.new_cdp_session(page)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"rec_{task['id']}_{site}_"))
        recorder = ScreencastRecorder(cdp, tmp_dir)
        recorder.start()

    browser_system = (
        f"You are a travel research assistant using a real Chrome browser starting on {site}. "
        "Use the browser tools to search, filter, check dates/airports/stays/advisories, and read live USD prices. "
        "Use efficient site controls when helpful (e.g. Google Flights Date Grid, Price Graph, airport lists, and filters). "
        "For hotels, Airbnb, Alaska Airlines points, or U.S. State Dept advisories you may navigate to Google Hotels "
        "(with &hl=en&gl=us&curr=USD), Booking.com, Airbnb, alaskaair.com, or travel.state.gov as needed. "
        "Match the exact passenger count (adults and children) requested by the user. "
        "Only report live USD prices you actually observe; never invent or estimate fares. "
        "If a site blocks access or cannot price a constraint, state that clearly. "
        "When you have the answer, stop and give a concise, structured final answer."
    )

    select_all_key = "Meta+A" if platform.system() == "Darwin" else "Control+A"
    started_at = utc_now()
    t0 = time.monotonic()
    llm_s = 0.0
    exec_s = 0.0
    in_tok = 0
    cache_write = 0
    cache_read = 0
    out_tok = 0
    turns = 0
    counts = {"navigate": 0, "click": 0, "type_text": 0, "press_key": 0, "scroll": 0, "wait": 0}
    answer = ""
    blocked = False
    error_msg = None

    try:
        obs_text, obs_b64 = observe_page(page)
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"TASK:\n{task['prompt']}\n\nCURRENT PAGE:\n{obs_text}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": obs_b64}},
                ],
            }
        ]

        for _ in range(max_turns):
            turns += 1
            # Preserve earlier messages verbatim so Anthropic prompt caching hits on every turn

            tl0 = time.monotonic()
            resp = client.messages.create(
                model=MODEL,
                max_tokens=2048,
                system=[{"type": "text", "text": browser_system, "cache_control": {"type": "ephemeral"}}],
                tools=BROWSER_TOOLS,
                messages=with_message_cache(messages),
            )
            llm_s += time.monotonic() - tl0
            in_tok += resp.usage.input_tokens
            cache_write += getattr(resp.usage, "cache_creation_input_tokens", 0) or 0
            cache_read += getattr(resp.usage, "cache_read_input_tokens", 0) or 0
            out_tok += resp.usage.output_tokens

            tool_uses = [b for b in resp.content if b.type == "tool_use"]
            if not tool_uses:
                answer = "\n".join(b.text for b in resp.content if b.type == "text").strip()
                break

            messages.append({"role": "assistant", "content": resp.content})
            te0 = time.monotonic()
            tool_results = []
            for tu in tool_uses:
                name = tu.name
                inp = dict(tu.input)
                if name in counts:
                    counts[name] += 1
                err = None
                try:
                    if name == "navigate":
                        page.goto(inp["url"], wait_until="domcontentloaded", timeout=25000)
                        page.wait_for_timeout(3500)
                    elif name == "click":
                        if inp.get("ref"):
                            page.locator(f"[data-capy-ref='{inp['ref']}']").first.click(timeout=5000)
                        else:
                            page.mouse.click(float(inp["x"]), float(inp["y"]))
                        page.wait_for_timeout(1200)
                    elif name == "type_text":
                        if inp.get("ref"):
                            page.locator(f"[data-capy-ref='{inp['ref']}']").first.click(timeout=5000)
                        elif inp.get("x") is not None and inp.get("y") is not None:
                            page.mouse.click(float(inp["x"]), float(inp["y"]))
                        if inp.get("clear", True):
                            page.keyboard.press(select_all_key)
                            page.keyboard.press("Backspace")
                        page.keyboard.type(inp["text"], delay=25)
                        if inp.get("press_enter"):
                            page.keyboard.press("Enter")
                        page.wait_for_timeout(1200)
                    elif name == "press_key":
                        page.keyboard.press(inp["key"])
                        page.wait_for_timeout(800)
                    elif name == "scroll":
                        dy = int(inp.get("pixels", 600)) * (1 if inp["direction"] == "down" else -1)
                        page.mouse.wheel(0, dy)
                        page.wait_for_timeout(700)
                    elif name == "wait":
                        sec = max(1.0, min(float(inp.get("seconds", 3)), 6.0))
                        page.wait_for_timeout(int(sec * 1000))
                    else:
                        err = f"unknown browser tool: {name}"
                except Exception as e:
                    err = str(e)[:250]

                obs_text, obs_b64 = observe_page(page)
                low = obs_text.lower()
                if any(w in low for w in BOT_BLOCK_PHRASES):
                    blocked = True
                prefix = f"ACTION ERROR: {err}\n\n" if err else "ACTION OK.\n\n"
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tu.id,
                    "content": [
                        {"type": "text", "text": prefix + obs_text},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": obs_b64}},
                    ],
                })
            exec_s += time.monotonic() - te0
            messages.append({"role": "user", "content": tool_results})
    except Exception as e:
        error_msg = str(e)[:300]
    finally:
        wall_s = time.monotonic() - t0
        finished_at = utc_now()
        video_file: str | None = None
        frames_count = 0
        if recorder is not None and video_dir is not None:
            out_mp4 = video_dir / f"{task['id']}_{site}.mp4"
            frames_count = len(recorder.frames)
            if recorder.stop_and_encode(out_mp4):
                video_file = f"videos/{out_mp4.name}"
        try:
            page.close()
        except Exception:
            pass

    failure_class = "none"
    if error_msg:
        failure_class = "harness"
    elif blocked and not answer:
        failure_class = "bot_block"
    elif not answer:
        failure_class = "agent"

    return {
        "run_id": run_id,
        "harness_version": HARNESS_VERSION,
        "model": MODEL,
        "started_at": started_at,
        "finished_at": finished_at,
        "currency": "USD",
        **geo,
        "task_id": task["id"],
        "slice": task["slice"],
        "arm": f"browser_{site}",
        "completed": bool(answer),
        "blocked": blocked,
        "failure_class": failure_class,
        "error": error_msg,
        "wall_s": round(wall_s, 2),
        "llm_s": round(llm_s, 2),
        "exec_s": round(exec_s, 2),
        "turns": turns,
        "action_counts": counts,
        "total_actions": sum(counts.values()),
        "input_tokens": in_tok,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cache_read,
        "output_tokens": out_tok,
        "llm_cost_usd": calc_llm_cost(in_tok, cache_write, cache_read, out_tok),
        "video": video_file,
        "frames": frames_count,
        "answer": answer,
    }


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with JSONL_LOCK:
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            done.add((r["task_id"], r["arm"]))
        except Exception:
            pass
    return done


def paired_worker(
    worker_idx: int,
    port: int,
    tasks_bucket: list[tuple[int, dict[str, Any]]],
    arms: list[str],
    out_jsonl: Path,
    done: set[tuple[str, str]],
    run_id: str,
    geo: dict[str, str],
    video_dir: Path | None,
) -> None:
    """Run assigned tasks back-to-back across arms, alternating order by task index."""
    client = anthropic.Anthropic()
    needs_browser = any(a.startswith("browser_") for a in arms)
    proc = None
    pw = None
    ctx = None
    profile_dir = Path(tempfile.mkdtemp(prefix=f"chrome_flights_w{worker_idx}_"))

    def _start_browser() -> None:
        nonlocal proc, pw, ctx
        proc = launch_chrome(port, profile_dir)
        pw = sync_playwright().start()
        browser = pw.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
        ctx = browser.contexts[0]

    def _stop_browser() -> None:
        nonlocal proc, pw, ctx
        try:
            if pw is not None:
                pw.stop()
        except Exception:
            pass
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        pw = None
        proc = None
        ctx = None

    try:
        if needs_browser:
            _start_browser()

        for task_idx, task in tasks_bucket:
            order = list(arms)
            if task_idx % 2 == 1 and len(order) > 1:
                order.reverse()
            for arm in order:
                if (task["id"], arm) in done:
                    continue
                if arm == "alexandria":
                    res = run_alexandria_task(client, task, run_id, geo)
                    append_jsonl(out_jsonl, res)
                    print(
                        f"[W{worker_idx}] ALEX   {task['id']}: ok={res['completed']} wall={res['wall_s']}s "
                        f"calls={res['api_calls']} cr={res['credits']} cost=${res['llm_cost_usd']}",
                        flush=True,
                    )
                elif arm in ("browser_google_flights", "browser_expedia"):
                    site = "google_flights" if arm == "browser_google_flights" else "expedia"
                    url = (
                        "https://www.google.com/travel/flights?curr=USD&hl=en&gl=us"
                        if site == "google_flights"
                        else "https://www.expedia.com/Flights"
                    )
                    try:
                        res = run_browser_task(client, ctx, task, site, url, run_id, geo, video_dir=video_dir)
                    except Exception as e:
                        print(f"[W{worker_idx}] RECOVERING Chrome on {task['id']}: {e}", flush=True)
                        _stop_browser()
                        time.sleep(1.5)
                        _start_browser()
                        res = run_browser_task(client, ctx, task, site, url, run_id, geo, video_dir=video_dir)
                    append_jsonl(out_jsonl, res)
                    print(
                        f"[W{worker_idx}] CHROME {task['id']} ({site}): ok={res['completed']} "
                        f"cls={res['failure_class']} wall={res['wall_s']}s acts={res['total_actions']} "
                        f"cost=${res['llm_cost_usd']}",
                        flush=True,
                    )
    finally:
        _stop_browser()
        shutil.rmtree(profile_dir, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the 60-task Alexandria vs Chrome flight-search benchmark.")
    ap.add_argument("--tasks-file", default=str(REPO_DIR / "tasks.json"))
    ap.add_argument("--out", default=str(REPO_DIR / "results" / "run_60.jsonl"))
    ap.add_argument(
        "--arm",
        choices=["all", "alexandria", "browser_google_flights", "browser_expedia"],
        default="all",
        help="'all' runs alexandria and browser_google_flights back-to-back per task.",
    )
    ap.add_argument("--workers", type=int, default=3, help="Concurrent worker threads (each with its own Chrome profile).")
    ap.add_argument("--limit", type=int, default=0, help="Optional limit on number of tasks (0 = all).")
    ap.add_argument("--task-ids", default="", help="Comma-separated subset of task IDs to run.")
    ap.add_argument("--record-videos", action="store_true", help="Record CDP screencast .mp4 for browser runs.")
    ap.add_argument("--video-dir", default="", help="Directory for recorded videos (defaults to <out_dir>/videos).")
    args = ap.parse_args()

    tasks = json.loads(Path(args.tasks_file).read_text())
    if args.task_ids:
        wanted = {x.strip() for x in args.task_ids.split(",") if x.strip()}
        tasks = [t for t in tasks if t["id"] in wanted]
    if args.limit > 0:
        tasks = tasks[: args.limit]

    arms = ["alexandria", "browser_google_flights"] if args.arm == "all" else [args.arm]
    out_jsonl = Path(args.out)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    video_dir = Path(args.video_dir) if args.video_dir else (out_jsonl.parent / "videos")
    if not args.record_videos:
        video_dir = None

    done = load_done(out_jsonl)
    geo = detect_ip_geo()
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    print(
        f"Run {run_id} | geo={geo['ip_country']}/{geo['ip_region']}/{geo['ip_city']} | "
        f"tasks={len(tasks)} | arms={arms} | already_done={len(done)}",
        flush=True,
    )

    indexed_tasks = list(enumerate(tasks))
    buckets: list[list[tuple[int, dict[str, Any]]]] = [[] for _ in range(max(1, args.workers))]
    for i, item in enumerate(indexed_tasks):
        buckets[i % len(buckets)].append(item)

    threads = []
    for w, bucket in enumerate(buckets):
        if not bucket:
            continue
        th = threading.Thread(
            target=paired_worker,
            args=(w + 1, 9222 + w, bucket, arms, out_jsonl, done, run_id, geo, video_dir),
            daemon=True,
        )
        th.start()
        threads.append(th)
    for th in threads:
        th.join()

    print("=== BENCHMARK RUN COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
