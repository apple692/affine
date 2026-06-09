"""Tensor-level safetensors merger.

Architecture-agnostic fallback for when mergekit can't handle a model
family (e.g. DeepSeek-V3 MoE). Operates directly on the on-disk tensors:
both repos must share the same set of tensor names (verified at runtime).

Supports:
    - linear: weighted average  out = wa * A + wb * B
    - slerp:  spherical linear interpolation between A and B with t = wb

Usage (programmatic):
    from tensor_merge import merge_safetensors_repos
    merge_safetensors_repos(
        repo_a="org/a", repo_b="org/b", out_dir=Path("./out"),
        method="slerp", weight_a=0.5, weight_b=0.5,
        dtype="bfloat16", use_cuda=True,
    )
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Iterable, Literal

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


Method = Literal["linear", "slerp"]


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# Files we copy verbatim from repo A's snapshot if present.
_COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
)


def _resolve_snapshot(repo: str) -> Path:
    """Return local snapshot dir, downloading only what we need."""
    return Path(
        snapshot_download(
            repo,
            allow_patterns=[
                "*.safetensors",
                "*.safetensors.index.json",
                *_COPY_FILES,
                "**/chat_template.jinja",
            ],
        )
    )


def _list_safetensors(snapshot: Path) -> list[Path]:
    return sorted(snapshot.glob("*.safetensors"))


def _build_name_to_file(shards: list[Path]) -> dict[str, Path]:
    name_to_file: dict[str, Path] = {}
    for shard in shards:
        with safe_open(str(shard), framework="pt") as f:
            for name in f.keys():
                name_to_file[name] = shard
    return name_to_file


def _slerp(a: torch.Tensor, b: torch.Tensor, t: float, eps: float = 1e-5) -> torch.Tensor:
    """Spherical linear interpolation. Falls back to lerp for ~parallel vectors."""
    a32 = a.to(torch.float32)
    b32 = b.to(torch.float32)
    a_flat = a32.flatten()
    b_flat = b32.flatten()
    na = torch.linalg.vector_norm(a_flat)
    nb = torch.linalg.vector_norm(b_flat)
    if na < eps or nb < eps:
        return ((1 - t) * a32 + t * b32).to(a.dtype)
    cos = torch.dot(a_flat, b_flat) / (na * nb)
    cos = cos.clamp(-1.0, 1.0)
    if abs(cos.item()) > 0.9995:
        return ((1 - t) * a32 + t * b32).to(a.dtype)
    omega = torch.arccos(cos)
    s = torch.sin(omega)
    out = (torch.sin((1 - t) * omega) / s) * a32 + (torch.sin(t * omega) / s) * b32
    return out.to(a.dtype)


def _linear(a: torch.Tensor, b: torch.Tensor, wa: float, wb: float) -> torch.Tensor:
    a32 = a.to(torch.float32)
    b32 = b.to(torch.float32)
    return (wa * a32 + wb * b32).to(a.dtype)


def _merge_one(
    a: torch.Tensor,
    b: torch.Tensor,
    method: Method,
    weight_a: float,
    weight_b: float,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    a = a.to(target_dtype)
    b = b.to(target_dtype)
    if method == "linear":
        out = _linear(a, b, weight_a, weight_b)
    elif method == "slerp":
        out = _slerp(a, b, weight_b)
    else:
        raise ValueError(f"unsupported method: {method}")
    return out.contiguous()


def _group_tensors_by_shard(
    name_to_file_a: dict[str, Path],
) -> dict[str, list[str]]:
    """Map each A-shard filename to the tensor names it owns."""
    out: dict[str, list[str]] = {}
    for name, path in name_to_file_a.items():
        out.setdefault(path.name, []).append(name)
    return out


def _find_chat_template_jinja(snapshot: Path) -> Path | None:
    direct = snapshot / "chat_template.jinja"
    if direct.is_file():
        return direct
    matches = sorted(snapshot.rglob("chat_template.jinja"))
    return matches[0] if matches else None


def _copy_aux_files(snapshot: Path, out_dir: Path) -> None:
    for fname in _COPY_FILES:
        if fname == "chat_template.jinja":
            src = _find_chat_template_jinja(snapshot)
            if src is not None:
                shutil.copy2(src, out_dir / fname)
            continue
        src = snapshot / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)


def merge_safetensors_repos(
    repo_a: str,
    repo_b: str,
    out_dir: Path,
    method: Method = "linear",
    weight_a: float = 0.5,
    weight_b: float = 0.5,
    dtype: str = "bfloat16",
    use_cuda: bool = False,
    progress: bool = True,
) -> None:
    if method not in ("linear", "slerp"):
        raise ValueError(f"tensor backend supports linear/slerp, not {method!r}")
    target_dtype = _DTYPE_MAP[dtype]
    device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")

    print(f"Resolving snapshots (HF cache will be reused)...")
    snap_a = _resolve_snapshot(repo_a)
    snap_b = _resolve_snapshot(repo_b)
    print(f"  A: {snap_a}")
    print(f"  B: {snap_b}")

    shards_a = _list_safetensors(snap_a)
    shards_b = _list_safetensors(snap_b)
    if not shards_a or not shards_b:
        raise SystemExit("no safetensors files found in one of the snapshots")

    name_to_a = _build_name_to_file(shards_a)
    name_to_b = _build_name_to_file(shards_b)

    only_a = set(name_to_a) - set(name_to_b)
    only_b = set(name_to_b) - set(name_to_a)
    if only_a or only_b:
        raise SystemExit(
            f"tensor name mismatch: A-only={len(only_a)} B-only={len(only_b)}; "
            "tensor-level merge requires identical tensor name sets."
        )
    print(f"  {len(name_to_a)} tensors per model, identical key sets")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Group by A's shard filename so output sharding mirrors A.
    a_shard_groups = _group_tensors_by_shard(name_to_a)

    total = sum(len(v) for v in a_shard_groups.values())
    done = 0
    weight_map: dict[str, str] = {}
    total_size = 0

    for shard_filename, names in a_shard_groups.items():
        # Open both source shards. B may have all needed tensors in a single
        # file or spread across multiple — we look up by name.
        a_path = snap_a / shard_filename
        merged_shard: dict[str, torch.Tensor] = {}
        with safe_open(str(a_path), framework="pt") as fa:
            for name in names:
                b_path = name_to_b[name]
                with safe_open(str(b_path), framework="pt") as fb:
                    ta = fa.get_tensor(name)
                    tb = fb.get_tensor(name)
                if device.type == "cuda":
                    ta = ta.to(device)
                    tb = tb.to(device)
                merged = _merge_one(
                    ta, tb, method, weight_a, weight_b, target_dtype
                )
                if device.type == "cuda":
                    merged = merged.cpu()
                merged_shard[name] = merged
                done += 1
                if progress and (done % 200 == 0 or done == total):
                    pct = 100.0 * done / total
                    print(
                        f"  merged {done}/{total} ({pct:5.1f}%)  "
                        f"[shard {shard_filename}: {name}]"
                    )

        out_shard_path = out_dir / shard_filename
        save_file(merged_shard, str(out_shard_path), metadata={"format": "pt"})
        size = out_shard_path.stat().st_size
        total_size += size
        for name in merged_shard:
            weight_map[name] = shard_filename
        print(f"  wrote {out_shard_path.name}  ({size / 1e9:.2f} GB)")
        # Free RAM before next shard.
        del merged_shard

    # If A had a multi-shard index, write a fresh one with our (identical)
    # sharding. If it was single-file, no index is needed.
    if len(a_shard_groups) > 1:
        index_path = out_dir / "model.safetensors.index.json"
        index_path.write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
        )
        print(f"  wrote {index_path.name}")

    _copy_aux_files(snap_a, out_dir)
    print(f"Done. Merged model at {out_dir}")
