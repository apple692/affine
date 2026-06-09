"""Pre-merge compatibility check for two HuggingFace models.

Inspects the ``config.json`` of two HF repos and reports per-axis whether
they are compatible for a whole-model merge (linear / slerp / ties / etc.
via mergekit). Emits a JSON report and a side-by-side bar-chart PNG.

Usage:
    python can_merge.py <repo_a> <repo_b> \\
        [--report report.json] [--plot compat.png] [--revision-a R] [--revision-b R]

Exits 0 if mergeable (no FAIL axes), 1 if any axis is FAIL.

Importable as a module:
    from can_merge import check_compatibility
    report = check_compatibility("org/a", "org/b")
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError


Severity = Literal["OK", "WARN", "FAIL"]

# (config_key, severity_when_mismatch, human_label)
# Order also drives chart axis ordering.
_AXES: list[tuple[str, Severity, str]] = [
    ("model_type", "FAIL", "model_type"),
    ("architectures", "FAIL", "architecture"),
    ("hidden_size", "FAIL", "hidden_size"),
    ("num_hidden_layers", "FAIL", "num_layers"),
    ("num_attention_heads", "FAIL", "num_heads"),
    ("num_key_value_heads", "FAIL", "num_kv_heads"),
    ("intermediate_size", "FAIL", "intermediate_size"),
    ("vocab_size", "FAIL", "vocab_size"),
    ("tie_word_embeddings", "FAIL", "tie_word_emb"),
    ("max_position_embeddings", "WARN", "max_pos_emb"),
    ("rope_theta", "WARN", "rope_theta"),
    ("torch_dtype", "WARN", "torch_dtype"),
    ("hidden_act", "WARN", "hidden_act"),
]


@dataclass
class AxisResult:
    name: str
    value_a: Any
    value_b: Any
    status: Severity
    note: str = ""


@dataclass
class CompatibilityReport:
    repo_a: str
    repo_b: str
    revision_a: str | None
    revision_b: str | None
    mergeable: bool
    axes: list[AxisResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_a": self.repo_a,
            "repo_b": self.repo_b,
            "revision_a": self.revision_a,
            "revision_b": self.revision_b,
            "mergeable": self.mergeable,
            "axes": [asdict(a) for a in self.axes],
        }


def _load_config(repo: str, revision: str | None) -> dict[str, Any]:
    try:
        path = hf_hub_download(repo, "config.json", revision=revision)
    except RepositoryNotFoundError as exc:
        raise SystemExit(f"Repo not found: {repo}") from exc
    except EntryNotFoundError as exc:
        raise SystemExit(f"No config.json in {repo}") from exc
    with open(path) as f:
        return json.load(f)


def _normalize(key: str, value: Any) -> Any:
    if value is None:
        return None
    if key == "architectures" and isinstance(value, list) and value:
        return value[0]
    return value


def _get_axis_value(cfg: dict[str, Any], key: str) -> Any:
    """Look up an axis value with backwards-compat fallbacks for renamed fields."""
    if key in cfg and cfg[key] is not None:
        return cfg[key]
    # transformers >= 5: torch_dtype was renamed to dtype.
    if key == "torch_dtype":
        return cfg.get("dtype")
    # transformers >= 5: rope params consolidated under rope_parameters.
    if key == "rope_theta":
        rp = cfg.get("rope_parameters")
        if isinstance(rp, dict):
            return rp.get("rope_theta")
    return cfg.get(key)


def check_compatibility(
    repo_a: str,
    repo_b: str,
    revision_a: str | None = None,
    revision_b: str | None = None,
) -> CompatibilityReport:
    cfg_a = _load_config(repo_a, revision_a)
    cfg_b = _load_config(repo_b, revision_b)

    axes: list[AxisResult] = []
    for key, severity, label in _AXES:
        va = _normalize(key, _get_axis_value(cfg_a, key))
        vb = _normalize(key, _get_axis_value(cfg_b, key))

        if va is None and vb is None:
            axes.append(
                AxisResult(label, va, vb, "OK", note="not declared on either model")
            )
            continue
        if va == vb:
            axes.append(AxisResult(label, va, vb, "OK"))
            continue

        # One side is None, the other isn't — treat as the configured severity
        # (the field is meaningful on at least one side).
        axes.append(AxisResult(label, va, vb, severity))

    mergeable = not any(a.status == "FAIL" for a in axes)
    return CompatibilityReport(
        repo_a=repo_a,
        repo_b=repo_b,
        revision_a=revision_a,
        revision_b=revision_b,
        mergeable=mergeable,
        axes=axes,
    )


_STATUS_GLYPH = {"OK": "[OK]  ", "WARN": "[WARN]", "FAIL": "[FAIL]"}


def print_report(report: CompatibilityReport) -> None:
    print(f"A: {report.repo_a}" + (f"@{report.revision_a}" if report.revision_a else ""))
    print(f"B: {report.repo_b}" + (f"@{report.revision_b}" if report.revision_b else ""))
    print()
    name_w = max(len(a.name) for a in report.axes)
    for a in report.axes:
        print(
            f"  {_STATUS_GLYPH[a.status]} {a.name.ljust(name_w)}  "
            f"A={a.value_a!r:<24} B={a.value_b!r}"
            + (f"  ({a.note})" if a.note else "")
        )
    print()
    fails = [a.name for a in report.axes if a.status == "FAIL"]
    warns = [a.name for a in report.axes if a.status == "WARN"]
    if fails:
        print(f"NOT MERGEABLE — incompatible on: {', '.join(fails)}")
    elif warns:
        print(f"MERGEABLE — proceed with caution. Warnings on: {', '.join(warns)}")
    else:
        print("MERGEABLE — full agreement on all axes.")


def save_plot(report: CompatibilityReport, path: str | Path) -> None:
    """Side-by-side categorical bar chart per axis (status colour-coded)."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    colour = {"OK": "#2ecc71", "WARN": "#f1c40f", "FAIL": "#e74c3c"}

    labels = [a.name for a in report.axes]
    values_a = [_to_float_or_hash(a.value_a) for a in report.axes]
    values_b = [_to_float_or_hash(a.value_b) for a in report.axes]
    statuses = [a.status for a in report.axes]

    n = len(labels)
    x = list(range(n))
    width = 0.4

    fig, ax = plt.subplots(figsize=(max(10, n * 0.9), 6))
    bars_a = ax.bar(
        [i - width / 2 for i in x],
        values_a,
        width,
        label=report.repo_a,
        color=[colour[s] for s in statuses],
        edgecolor="#333",
        linewidth=0.6,
    )
    bars_b = ax.bar(
        [i + width / 2 for i in x],
        values_b,
        width,
        label=report.repo_b,
        color=[colour[s] for s in statuses],
        edgecolor="#333",
        linewidth=0.6,
        hatch="//",
    )

    # Annotate bars with the actual (possibly non-numeric) value.
    for bars, results, side in (
        (bars_a, [a.value_a for a in report.axes], "A"),
        (bars_b, [a.value_b for a in report.axes], "B"),
    ):
        for bar, val in zip(bars, results):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                _short(val),
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=0,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yscale("symlog")
    ax.set_ylabel("value (symlog scale)")
    title_status = "MERGEABLE" if report.mergeable else "NOT MERGEABLE"
    ax.set_title(
        f"{title_status}\n{report.repo_a}  vs  {report.repo_b}",
        fontsize=11,
    )

    legend_handles = [
        mpatches.Patch(color=colour["OK"], label="OK (match)"),
        mpatches.Patch(color=colour["WARN"], label="WARN"),
        mpatches.Patch(color=colour["FAIL"], label="FAIL"),
        mpatches.Patch(facecolor="white", edgecolor="#333", label="A = solid"),
        mpatches.Patch(facecolor="white", edgecolor="#333", hatch="//", label="B = hatched"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _to_float_or_hash(v: Any) -> float:
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if isinstance(v, (int, float)):
        return float(v)
    if v is None:
        return 0.0
    # Stable hash so different strings render at different heights without
    # being too far apart.
    return float(abs(hash(str(v))) % 1000)


def _short(v: Any) -> str:
    s = str(v)
    return s if len(s) <= 14 else s[:12] + ".."


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Check whether two HF models can be merged."
    )
    p.add_argument("repo_a", help="First HF repo, e.g. org/model_a")
    p.add_argument("repo_b", help="Second HF repo, e.g. org/model_b")
    p.add_argument("--revision-a", default=None, help="Revision/branch for repo A")
    p.add_argument("--revision-b", default=None, help="Revision/branch for repo B")
    p.add_argument(
        "--report",
        default=None,
        help="Path to write JSON report (default: skip)",
    )
    p.add_argument(
        "--plot",
        default=None,
        help="Path to write compatibility bar chart PNG (default: skip)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    report = check_compatibility(
        args.repo_a, args.repo_b, args.revision_a, args.revision_b
    )
    print_report(report)

    if args.report:
        Path(args.report).write_text(json.dumps(report.to_dict(), indent=2))
        print(f"\nWrote JSON report -> {args.report}")
    if args.plot:
        save_plot(report, args.plot)
        print(f"Wrote compatibility chart -> {args.plot}")

    return 0 if report.mergeable else 1


if __name__ == "__main__":
    sys.exit(main())
