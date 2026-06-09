#!/usr/bin/env python3
"""List miners from the Affine rank API, with optional prefix filter + JSON export.

Fetches ``GET /api/v1/rank/current`` and collects miner records from the
queue (and optionally champion, battle, scores). By default filters models
whose HuggingFace repo id starts with ``0xbidkslj2`` or ``prexpert`` and
writes the list to a JSON file.

Usage:
    python scripts/check_queue.py
    python scripts/check_queue.py -o scripts/selected_models.json
    python scripts/check_queue.py --prefix 0xbidkslj2 --prefix prexpert -o out.json
    python scripts/check_queue.py --all-models          # no prefix filter
    python scripts/check_queue.py --source queue        # queue only
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable


DEFAULT_API_URL = "https://api.affine.io/api/v1"
DEFAULT_QUEUE_LIMIT = 256
DEFAULT_PREFIXES = ("0xbidkslj2", "prexpert")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "selected_models.json"


def _fetch_rank_current(
    base_url: str,
    *,
    queue_limit: int,
    top: int,
    timeout: float,
) -> dict[str, Any]:
    base = base_url.rstrip("/")
    query = urllib.parse.urlencode({"queue_limit": queue_limit, "top": top})
    url = f"{base}/rank/current?{query}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code} from {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"Failed to reach {url}: {exc.reason}") from exc
    data = json.loads(body)
    if not isinstance(data, dict):
        raise SystemExit(f"Unexpected response type from {url}")
    return data


def _model_name(entry: dict[str, Any]) -> str:
    return str(entry.get("model") or "")


def _matches_prefix(model: str, prefixes: tuple[str, ...]) -> bool:
    return any(model.startswith(p) for p in prefixes)


def _filter_by_prefix(
    entries: Iterable[dict[str, Any]],
    prefixes: tuple[str, ...],
) -> list[dict[str, Any]]:
    return [e for e in entries if _matches_prefix(_model_name(e), prefixes)]


def _collect_miners(
    payload: dict[str, Any],
    *,
    source: str,
) -> list[dict[str, Any]]:
    """Gather miner dicts from rank/current (deduped by uid + revision)."""
    out: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()

    def add(entry: dict[str, Any], origin: str) -> None:
        if not isinstance(entry, dict):
            return
        uid = entry.get("uid")
        revision = entry.get("revision") or entry.get("model_revision") or ""
        hotkey = entry.get("hotkey") or entry.get("miner_hotkey") or ""
        key = (uid, revision, hotkey)
        if key in seen:
            return
        seen.add(key)
        row = dict(entry)
        row["source"] = origin
        if "hotkey" not in row and row.get("miner_hotkey"):
            row["hotkey"] = row["miner_hotkey"]
        if "revision" not in row and row.get("model_revision"):
            row["revision"] = row["model_revision"]
        out.append(row)

    if source in ("queue", "all"):
        queue = payload.get("queue")
        if isinstance(queue, list):
            for entry in queue:
                add(entry, "queue")

    if source == "all":
        window = payload.get("window")
        if isinstance(window, dict):
            champion = window.get("champion")
            if isinstance(champion, dict):
                add(champion, "champion")
            battle = window.get("battle")
            if isinstance(battle, dict):
                challenger = battle.get("challenger")
                if isinstance(challenger, dict):
                    add(challenger, "battle")
            for pc in window.get("past_champions") or []:
                if isinstance(pc, dict):
                    add(pc, "past_champion")

        scores_wrap = payload.get("scores")
        if isinstance(scores_wrap, dict):
            for entry in scores_wrap.get("scores") or []:
                if isinstance(entry, dict):
                    add(entry, "scores")

    return out


def _format_row(entry: dict[str, Any]) -> str:
    pos = entry.get("position", "-")
    uid = entry.get("uid", "?")
    hotkey = entry.get("hotkey") or entry.get("miner_hotkey") or ""
    model = _model_name(entry)
    revision = entry.get("revision") or entry.get("model_revision") or ""
    first_block = entry.get("first_block", "")
    status = entry.get("challenge_status") or entry.get("source") or ""
    origin = entry.get("source", "")
    rev_short = revision[:12] + "..." if len(revision) > 12 else revision
    hk_short = hotkey[:16] + "..." if len(hotkey) > 16 else hotkey
    return (
        f"{str(pos):>4}  uid={uid:<4}  block={first_block}  {status:<12}  "
        f"{hk_short:<19}  rev={rev_short:<15}  [{origin}]  {model}"
    )


def _print_context(window: dict[str, Any] | None) -> None:
    if not window:
        return
    champion = window.get("champion")
    battle = window.get("battle")
    refresh = window.get("task_refresh_block")
    print("Live window")
    print("-" * 80)
    if champion:
        print(
            f"  Champion: uid={champion.get('uid')}  "
            f"model={champion.get('model')}"
        )
    else:
        print("  Champion: (none)")
    if battle and battle.get("challenger"):
        ch = battle["challenger"]
        print(
            f"  In battle: uid={ch.get('uid')}  "
            f"model={ch.get('model')}  "
            f"(started block {battle.get('started_at_block')})"
        )
    else:
        print("  In battle: (none)")
    if refresh is not None:
        print(f"  Task refresh block: {refresh}")
    print()


def _save_json(path: Path, records: list[dict[str, Any]], *, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "filters": meta,
        "count": len(records),
        "miners": records,
    }
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter Affine miners by model prefix and save as JSON.",
    )
    parser.add_argument(
        "--api-url",
        default=os.getenv("API_URL", DEFAULT_API_URL),
        help=f"API base URL (default: {DEFAULT_API_URL} or $API_URL)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_QUEUE_LIMIT,
        metavar="N",
        help=f"queue_limit for API (1-256, default {DEFAULT_QUEUE_LIMIT})",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=256,
        help="Scores section size passed to the API (default 256)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds (default 30)",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        dest="prefixes",
        metavar="PREFIX",
        help=(
            "Model name prefix to keep (repeatable). "
            f"Default: {', '.join(DEFAULT_PREFIXES)}"
        ),
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Disable prefix filter; include every collected miner",
    )
    parser.add_argument(
        "--source",
        choices=("queue", "all"),
        default="all",
        help="queue = queue only; all = queue + champion + battle + scores (default)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Write filtered list to this JSON file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print only; do not write JSON file",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print filtered JSON to stdout (implies compact machine output)",
    )
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Skip champion / active-battle header",
    )
    args = parser.parse_args(argv)

    prefixes = tuple(args.prefixes) if args.prefixes else DEFAULT_PREFIXES
    limit = max(1, min(int(args.limit), 256))
    payload = _fetch_rank_current(
        args.api_url,
        queue_limit=limit,
        top=max(1, min(int(args.top), 256)),
        timeout=args.timeout,
    )

    collected = _collect_miners(payload, source=args.source)
    if args.all_models:
        filtered = collected
    else:
        filtered = _filter_by_prefix(collected, prefixes)

    meta = {
        "prefixes": list(prefixes) if not args.all_models else None,
        "source": args.source,
        "api_url": args.api_url.rstrip("/"),
    }

    if args.json:
        print(json.dumps({"filters": meta, "count": len(filtered), "miners": filtered}, indent=2))
        return 0

    if not args.no_context:
        window = payload.get("window")
        _print_context(window if isinstance(window, dict) else None)

    label = "all collected" if args.all_models else f"prefix {list(prefixes)}"
    print(f"Matching miners ({label}): {len(filtered)} / {len(collected)} collected")
    print("-" * 80)
    if not filtered:
        print("  (none)")
    else:
        print(
            f"{'pos':>4}  {'uid':<8}  {'block':<10}  {'status':<12}  "
            f"{'hotkey':<19}  {'revision':<17}  source  model"
        )
        print("-" * 80)
        for entry in filtered:
            print(_format_row(entry))

    if not args.no_save:
        _save_json(args.output, filtered, meta=meta)
        print(f"\nSaved {len(filtered)} miner(s) -> {args.output.resolve()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
