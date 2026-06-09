"""
``af eval-all`` — evaluate one model locally across all scoring environments.

Runs the same Affinetes Docker evaluators the production executor uses,
one environment at a time, and reports per-env average scores. Task IDs
are chosen with :class:`WindowSampler` (same logic as the scheduler) unless
``--task-id-range`` pins an explicit range for every env.

Usage:
    af eval-all --base-url http://localhost:8000/v1 --model myuser/my-model \\
        --network-host --tasks-per-env 5

    # Production-sized sample counts (200 tasks × 4 envs + 100 MEMORY):
    af eval-all --base-url ... --model ... --full --network-host
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple

import click

from affine.src.miner.eval import (
    _evaluate_one,
    _load_environment,
)
from affine.src.scorer.dataset_range_resolver import resolve_dataset_range
from affine.src.scorer.sampler import EnvSamplingConfig, WindowSampler
from affine.src.scorer.window_state import EnvConfig, _env_from_payload

_SYSTEM_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "database" / "system_config.json"
)

# Stable display order for the five production scoring envs.
_SCORING_ENV_ORDER = (
    "SWE-INFINITE",
    "LIVEWEB",
    "NAVWORLD",
    "MEMORY",
    "TERMINAL",
)


def _load_system_config() -> dict[str, Any]:
    if not _SYSTEM_CONFIG_PATH.is_file():
        raise click.ClickException(
            f"system_config not found: {_SYSTEM_CONFIG_PATH}"
        )
    with _SYSTEM_CONFIG_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def _scoring_environments(
    *,
    only: Optional[Tuple[str, ...]] = None,
) -> Dict[str, EnvConfig]:
    """Scoring envs from seed ``system_config.json`` (enabled sampling + scoring)."""
    raw = _load_system_config().get("environments") or {}
    out: Dict[str, EnvConfig] = {}
    for name, payload in raw.items():
        cfg = _env_from_payload(payload)
        if not cfg.enabled_for_sampling or not cfg.enabled_for_scoring:
            continue
        if only and name.upper() not in {e.upper() for e in only}:
            continue
        out[name] = cfg
    if not out:
        raise click.ClickException("no scoring environments found in system_config")
    return out


def _resolve_env_name(name: str) -> str:
    """Map config key to a name accepted by ``ENV_CONFIGS`` / ``af eval``."""
    from affine.core.environments import ENV_CONFIGS

    if name in ENV_CONFIGS:
        return name
    upper = name.upper()
    for key in ENV_CONFIGS:
        if key.upper() == upper:
            return key
    raise click.ClickException(
        f"environment {name!r} is in system_config but missing from ENV_CONFIGS"
    )


async def _resolve_dataset_range(cfg: EnvConfig) -> List[List[int]]:
    if cfg.dataset_range_source:
        fresh = await resolve_dataset_range(cfg.dataset_range_source)
        if fresh:
            return fresh
    return list(cfg.dataset_range)


async def _task_ids_for_env(
    env_name: str,
    cfg: EnvConfig,
    *,
    tasks_per_env: int,
    window_id: int,
    block_start: int,
    task_id_range: Optional[Tuple[int, int]],
) -> List[int]:
    if task_id_range is not None:
        start, end = task_id_range
        return list(range(start, end))

    dataset_range = await _resolve_dataset_range(cfg)
    sampler_cfg = EnvSamplingConfig(
        env=env_name,
        dataset_range=dataset_range,
        sampling_count=tasks_per_env,
        mode=cfg.sampling_mode,
    )
    picked = WindowSampler().generate(
        window_id, block_start, {env_name: sampler_cfg},
    )
    return picked.get(env_name, [])


async def _close_env(env_instance: Any) -> None:
    close = getattr(getattr(env_instance, "env", None), "close", None)
    if not callable(close):
        return
    try:
        if asyncio.iscoroutinefunction(close):
            await close()
        else:
            close()
    except Exception:
        pass


async def _evaluate_env(
    env_name: str,
    cfg: EnvConfig,
    *,
    base_url: str,
    model: str,
    task_ids: List[int],
    temperature: float,
    max_retries: int,
    delay: float,
    network_host: bool,
    basilica: bool,
) -> Dict[str, Any]:
    resolved = _resolve_env_name(env_name)
    click.echo(
        f"\n{'=' * 60}\n"
        f"  Environment: {env_name}  ({resolved})\n"
        f"  Tasks: {len(task_ids)}  mode: {cfg.sampling_mode}\n"
        f"{'=' * 60}"
    )
    env_instance = _load_environment(
        resolved, network_host=network_host, basilica=basilica,
    )
    results: List[Dict[str, Any]] = []
    try:
        total = len(task_ids)
        for offset, tid in enumerate(task_ids, start=1):
            click.echo(f"  [{offset}/{total}] task_id={tid}...", nl=False)
            result = await _evaluate_one(
                env_instance,
                {
                    "base_url": base_url,
                    "model": model,
                    "temperature": temperature,
                    "task_id": tid,
                },
                max_retries,
            )
            click.echo(
                f" score={float(result.get('score', 0.0) or 0.0):.4f}  "
                f"latency={float(result.get('latency_seconds', 0.0) or 0.0):.2f}s  "
                f"ok={result.get('success', False)}"
            )
            results.append(result)
            if delay > 0 and offset < total:
                await asyncio.sleep(delay)
    finally:
        await _close_env(env_instance)

    scores = [
        float(r.get("score", 0.0) or 0.0)
        for r in results
        if r.get("success")
    ]
    ok_count = len(scores)
    fail_count = len(results) - ok_count
    avg_score = mean(scores) if scores else 0.0
    return {
        "env": env_name,
        "resolved_name": resolved,
        "sampling_mode": cfg.sampling_mode,
        "sampling_count_config": cfg.sampling_count,
        "task_ids": task_ids,
        "samples": len(results),
        "successful_samples": ok_count,
        "failed_samples": fail_count,
        "average_score": avg_score,
        "total_score": sum(scores),
        "results": results,
    }


def _ordered_env_names(envs: Dict[str, EnvConfig]) -> List[str]:
    ordered = [e for e in _SCORING_ENV_ORDER if e in envs]
    for name in sorted(envs):
        if name not in ordered:
            ordered.append(name)
    return ordered


def _print_final_summary(rows: List[Dict[str, Any]]) -> None:
    click.echo("\n" + "=" * 60)
    click.echo("  eval-all summary (scoring environments)")
    click.echo("=" * 60)
    name_w = max(len(r["env"]) for r in rows)
    for row in rows:
        click.echo(
            f"  {row['env'].ljust(name_w)}  "
            f"avg={row['average_score']:.4f}  "
            f"ok={row['successful_samples']}/{row['samples']}  "
            f"mode={row['sampling_mode']}"
        )
    if rows:
        macro = mean(r["average_score"] for r in rows)
        click.echo(f"\n  macro-average (mean of env averages): {macro:.4f}")
    click.echo("=" * 60)


async def _run(
    *,
    base_url: str,
    model: str,
    tasks_per_env: int,
    full: bool,
    temperature: float,
    window_id: int,
    block_start: int,
    task_id_range: Optional[Tuple[int, int]],
    network_host: bool,
    basilica: bool,
    delay: float,
    max_retries: int,
    output: Optional[str],
    only_envs: Optional[Tuple[str, ...]],
    continue_on_error: bool,
) -> None:
    envs = _scoring_environments(only=only_envs)
    env_order = _ordered_env_names(envs)
    click.echo(
        f"Scoring environments ({len(env_order)}): {', '.join(env_order)}"
    )
    if full:
        click.echo(
            "Using production sampling_count per env "
            "(see system_config.json)."
        )
    else:
        click.echo(f"Tasks per env: {tasks_per_env}  (pass --full for production counts)")

    per_env_rows: List[Dict[str, Any]] = []
    errors: List[str] = []

    for env_name in env_order:
        cfg = envs[env_name]
        n_tasks = cfg.sampling_count if full else tasks_per_env
        try:
            task_ids = await _task_ids_for_env(
                env_name,
                cfg,
                tasks_per_env=n_tasks,
                window_id=window_id,
                block_start=block_start,
                task_id_range=task_id_range,
            )
            if not task_ids:
                raise click.ClickException(f"no task_ids generated for {env_name}")
            row = await _evaluate_env(
                env_name,
                cfg,
                base_url=base_url,
                model=model,
                task_ids=task_ids,
                temperature=temperature,
                max_retries=max_retries,
                delay=delay,
                network_host=network_host,
                basilica=basilica,
            )
            per_env_rows.append(row)
            click.echo(
                f"  → {env_name} done: avg={row['average_score']:.4f} "
                f"({row['successful_samples']}/{row['samples']} ok)"
            )
        except Exception as exc:
            msg = f"{env_name}: {type(exc).__name__}: {exc}"
            errors.append(msg)
            click.echo(f"  ✗ {msg}", err=True)
            if not continue_on_error:
                raise

    summary: Dict[str, Any] = {
        "model": model,
        "base_url": base_url,
        "temperature": temperature,
        "window_id": window_id,
        "block_start": block_start,
        "full_sampling": full,
        "environments": per_env_rows,
        "macro_average_score": (
            mean(r["average_score"] for r in per_env_rows) if per_env_rows else 0.0
        ),
        "errors": errors,
    }

    if output is None:
        ts = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        output = f"eval/results_all_{ts}.json"
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    click.echo(f"\n✓ Full report saved to {out_path}")

    if per_env_rows:
        _print_final_summary(per_env_rows)
    if errors:
        raise SystemExit(1)


@click.command("eval-all")
@click.option("--base-url", "-b", required=True,
              help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1).")
@click.option("--model", "-m", required=True,
              help="Model name the endpoint expects in chat-completions requests.")
@click.option(
    "--tasks-per-env",
    type=int,
    default=5,
    show_default=True,
    help="Number of task_ids per env (ignored when --full or --task-id-range).",
)
@click.option(
    "--full",
    is_flag=True,
    default=False,
    help="Use production sampling_count from system_config (200/100 per env).",
)
@click.option(
    "--task-id-range",
    nargs=2,
    type=int,
    default=None,
    help="Use the same [start end) task_id range for every env (overrides sampling).",
)
@click.option("--window-id", type=int, default=0, show_default=True,
              help="Window id for deterministic random task selection.")
@click.option("--block-start", type=int, default=0, show_default=True,
              help="Block start seed for deterministic random task selection.")
@click.option("--temperature", type=float, default=0.0, show_default=True)
@click.option("--network-host", is_flag=True, default=False,
              help="Docker host networking (needed for localhost --base-url).")
@click.option("--basilica", is_flag=True, default=False,
              help="Run env containers on Basilica (needs BASILICA_API_TOKEN).")
@click.option("--delay", type=float, default=0.0, show_default=True,
              help="Seconds between tasks within an env.")
@click.option("--max-retries", type=int, default=3, show_default=True)
@click.option("--output", "-o", default=None,
              help="JSON report path (default: eval/results_all_<ts>.json).")
@click.option(
    "--env",
    "only_envs",
    multiple=True,
    help="Run only these envs (default: all five scoring envs). Repeatable.",
)
@click.option(
    "--continue-on-error",
    is_flag=True,
    default=False,
    help="If one env fails, continue with the remaining envs.",
)
def eval_all_cmd(
    base_url: str,
    model: str,
    tasks_per_env: int,
    full: bool,
    task_id_range: Optional[Tuple[int, int]],
    window_id: int,
    block_start: int,
    temperature: float,
    network_host: bool,
    basilica: bool,
    delay: float,
    max_retries: int,
    output: Optional[str],
    only_envs: Tuple[str, ...],
    continue_on_error: bool,
) -> None:
    """Evaluate a model locally across all production scoring environments."""
    if tasks_per_env < 1 and not full and task_id_range is None:
        raise click.UsageError("--tasks-per-env must be >= 1")
    if full and task_id_range is not None:
        raise click.UsageError("cannot use --full with --task-id-range")
    if task_id_range is not None and task_id_range[0] >= task_id_range[1]:
        raise click.UsageError("--task-id-range start must be < end")

    asyncio.run(
        _run(
            base_url=base_url,
            model=model,
            tasks_per_env=tasks_per_env,
            full=full,
            temperature=temperature,
            window_id=window_id,
            block_start=block_start,
            task_id_range=task_id_range,
            network_host=network_host,
            basilica=basilica,
            delay=delay,
            max_retries=max_retries,
            output=output,
            only_envs=only_envs or None,
            continue_on_error=continue_on_error,
        )
    )
