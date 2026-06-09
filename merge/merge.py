"""Merge two HuggingFace models and push the result private.

Two backends:
    * ``mergekit``: full-featured (linear, slerp, task_arithmetic, ties, dare_ties)
      but limited to architectures mergekit knows about.
    * ``tensor``: in-house safetensors-level merger. Architecture-agnostic
      (works on DeepSeek-V3 MoE, etc.) but only supports ``linear`` and ``slerp``.

``--backend auto`` (default) tries mergekit first and falls back to ``tensor``
when mergekit can't infer the architecture (typical for new MoE models),
provided the chosen method is linear or slerp.

Usage:
    python merge.py <repo_a> <repo_b> \\
        --output <user_or_org>/<name> \\
        [--method linear|slerp|task_arithmetic|ties|dare_ties] \\
        [--backend auto|mergekit|tensor] \\
        [--weight-a 0.5] [--weight-b 0.5] \\
        [--base <repo>]                    # task_arithmetic / ties / dare_ties only
        [--workdir ./mergekit_out] \\
        [--dtype float16|bfloat16|float32] \\
        [--no-check]                       # skip can_merge gate
        [--public]                         # upload as public (default: private)
        [--token TOKEN]                    # else uses $HF_TOKEN or huggingface-cli login

Workflow:
    1. Run can_merge.check_compatibility(); abort on FAIL unless --no-check.
    2. Run the chosen backend (or auto) on GPU.
    3. Ensure chat_template.jinja and generation_config.json from the source
       repos are present in the output.
    4. Push the merged model + tokenizer to <output> as a private repo.
    5. After a successful upload, free disk: delete the local workdir and
       purge the HF cache for both source repos. Opt out with
       --keep-workdir / --keep-cache.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import yaml
from huggingface_hub import HfApi, create_repo, login, snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

from can_merge import check_compatibility, print_report, save_plot
from tensor_merge import merge_safetensors_repos


SUPPORTED_METHODS = ("linear", "slerp", "task_arithmetic", "ties", "dare_ties")
NEEDS_BASE = {"task_arithmetic", "ties", "dare_ties"}
TENSOR_BACKEND_METHODS = {"linear", "slerp"}

# mergekit's auto-arch inferrer raises this exact phrase when it gives up
# on MoE / multi-indexed tensor names. Used to trigger auto-fallback.
_MERGEKIT_AUTO_ARCH_HINTS = (
    "more than one layer index",
    "No JSON architecture found",
)

_CHAT_TEMPLATE_FILENAME = "chat_template.jinja"
_CHAT_TEMPLATE_PATTERNS = (_CHAT_TEMPLATE_FILENAME, f"**/{_CHAT_TEMPLATE_FILENAME}")

_GENERATION_CONFIG_FILENAME = "generation_config.json"
_GENERATION_CONFIG_PATTERNS = (
    _GENERATION_CONFIG_FILENAME,
    f"**/{_GENERATION_CONFIG_FILENAME}",
)


def _build_mergekit_yaml(
    repo_a: str,
    repo_b: str,
    method: str,
    weight_a: float,
    weight_b: float,
    base: str | None,
    dtype: str,
) -> dict:
    if method == "linear":
        return {
            "merge_method": "linear",
            "models": [
                {"model": repo_a, "parameters": {"weight": weight_a}},
                {"model": repo_b, "parameters": {"weight": weight_b}},
            ],
            "dtype": dtype,
        }

    if method == "slerp":
        # SLERP needs a base_model and a single t parameter (interpolation factor
        # toward the second model). Re-use weight_b as t so the same CLI flag works.
        return {
            "merge_method": "slerp",
            "base_model": repo_a,
            "models": [
                {"model": repo_a},
                {"model": repo_b},
            ],
            "parameters": {"t": weight_b},
            "dtype": dtype,
        }

    # task_arithmetic / ties / dare_ties
    if base is None:
        raise SystemExit(
            f"--base is required for merge_method={method}. "
            "Pick a common ancestor (typically the pretrained base model)."
        )
    cfg: dict = {
        "merge_method": method,
        "base_model": base,
        "models": [
            {
                "model": repo_a,
                "parameters": {"weight": weight_a, "density": 0.5},
            },
            {
                "model": repo_b,
                "parameters": {"weight": weight_b, "density": 0.5},
            },
        ],
        "dtype": dtype,
    }
    if method == "ties":
        cfg["parameters"] = {"normalize": True}
    if method == "dare_ties":
        cfg["parameters"] = {"normalize": True}
    return cfg


def _run_mergekit(merge_dict: dict, out_path: Path, use_cuda: bool) -> None:
    from mergekit.config import MergeConfiguration
    from mergekit.merge import MergeOptions, run_merge

    cfg = MergeConfiguration.model_validate(merge_dict)
    options = MergeOptions(
        cuda=use_cuda,
        copy_tokenizer=True,
        write_model_card=False,
        safe_serialization=True,
        lazy_unpickle=False,
        low_cpu_memory=False,
    )
    run_merge(cfg, str(out_path), options=options, config_source=yaml.safe_dump(merge_dict))


def _push_to_hub(local_dir: Path, repo_id: str, private: bool, token: str | None) -> str:
    if token:
        login(token=token, add_to_git_credential=False)

    create_repo(repo_id, private=private, exist_ok=True, repo_type="model", token=token)
    api = HfApi(token=token)
    api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Merged model from {local_dir.name}",
    )
    return f"https://huggingface.co/{repo_id}"


def _find_repo_file(snapshot: Path, filename: str) -> Path | None:
    """Return ``filename`` inside a repo snapshot, if present (root or nested)."""
    direct = snapshot / filename
    if direct.is_file():
        return direct
    matches = sorted(snapshot.rglob(filename))
    return matches[0] if matches else None


def _ensure_repo_file(
    out_dir: Path,
    repos: tuple[str, ...],
    filename: str,
    patterns: tuple[str, ...],
    warn_suffix: str,
    overwrite: bool = False,
) -> None:
    """Copy ``filename`` into the merged output from the first repo that has it.

    ``repos`` is tried in order, so the preferred source comes first. When
    ``overwrite`` is False an existing file in ``out_dir`` is left untouched;
    when True it is replaced with the source repo's copy.
    """
    dest = out_dir / filename
    if dest.is_file() and not overwrite:
        return

    for repo in repos:
        snap = Path(snapshot_download(repo, allow_patterns=list(patterns)))
        src = _find_repo_file(snap, filename)
        if src is None:
            continue
        shutil.copy2(src, dest)
        print(f"Copied {filename} from {repo} -> {dest}")
        return

    print(f"WARN: {filename} not found in {' or '.join(repos)}; {warn_suffix}")


def _ensure_chat_template_jinja(out_dir: Path, repo_a: str, repo_b: str) -> None:
    """Copy chat_template.jinja into the merged output when mergekit omits it."""
    _ensure_repo_file(
        out_dir,
        (repo_a, repo_b),
        _CHAT_TEMPLATE_FILENAME,
        _CHAT_TEMPLATE_PATTERNS,
        "merged model may lack a chat template.",
    )


def _ensure_generation_config(out_dir: Path, repo_a: str, repo_b: str) -> None:
    """Copy generation_config.json from the second repo (repo_b) into the output.

    repo_b is preferred so the merged model inherits its generation defaults;
    repo_a is only a fallback. Any backend-produced file is overwritten so the
    result reliably matches repo_b.
    """
    _ensure_repo_file(
        out_dir,
        (repo_b, repo_a),
        _GENERATION_CONFIG_FILENAME,
        _GENERATION_CONFIG_PATTERNS,
        "merged model may lack default generation parameters.",
        overwrite=True,
    )


def _is_mergekit_auto_arch_failure(exc: BaseException) -> bool:
    msg = str(exc)
    return any(hint in msg for hint in _MERGEKIT_AUTO_ARCH_HINTS)


def _run_mergekit_or_raise(args, use_cuda: bool) -> None:
    merge_cfg = _build_mergekit_yaml(
        repo_a=args.repo_a,
        repo_b=args.repo_b,
        method=args.method,
        weight_a=args.weight_a,
        weight_b=args.weight_b,
        base=args.base,
        dtype=args.dtype,
    )
    print("Mergekit config:")
    print(yaml.safe_dump(merge_cfg, sort_keys=False))
    print(f"Running mergekit (cuda={use_cuda}) -> {args.workdir}")
    _run_mergekit(merge_cfg, args.workdir, use_cuda=use_cuda)


def _run_tensor_backend(args, use_cuda: bool) -> None:
    if args.method not in TENSOR_BACKEND_METHODS:
        raise SystemExit(
            f"--backend tensor only supports linear/slerp, not {args.method!r}. "
            "Use --backend mergekit or change --method."
        )
    print(
        f"Running tensor backend (method={args.method}, cuda={use_cuda}) "
        f"-> {args.workdir}"
    )
    merge_safetensors_repos(
        repo_a=args.repo_a,
        repo_b=args.repo_b,
        out_dir=args.workdir,
        method=args.method,
        weight_a=args.weight_a,
        weight_b=args.weight_b,
        dtype=args.dtype,
        use_cuda=use_cuda,
    )


def _do_merge(args, use_cuda: bool) -> str:
    """Run the chosen backend, with auto-fallback. Returns the backend name used."""
    if args.backend == "tensor":
        _run_tensor_backend(args, use_cuda)
        return "tensor"
    if args.backend == "mergekit":
        _run_mergekit_or_raise(args, use_cuda)
        return "mergekit"
    # auto
    try:
        _run_mergekit_or_raise(args, use_cuda)
        return "mergekit"
    except Exception as exc:
        if not _is_mergekit_auto_arch_failure(exc):
            raise
        if args.method not in TENSOR_BACKEND_METHODS:
            print(
                f"\nmergekit failed with: {exc}\n"
                f"Cannot auto-fall-back: method={args.method!r} requires mergekit."
            )
            raise
        print(
            f"\nmergekit cannot infer this architecture ({exc}).\n"
            "Falling back to tensor-level backend (linear/slerp only).\n"
        )
        # Reset workdir; mergekit may have left a partial output.
        if args.workdir.exists():
            shutil.rmtree(args.workdir)
        args.workdir.mkdir(parents=True)
        _run_tensor_backend(args, use_cuda)
        return "tensor (auto-fallback)"


def _purge_hf_cache(repo_id: str) -> int:
    """Delete the HF hub cache directory for a single repo. Returns bytes freed.

    The HF cache stores snapshots/<rev>/<file> as symlinks pointing into
    blobs/<hash>. We count only the real files (the blobs) to avoid
    double-counting via the snapshot symlinks.
    """
    cache_dir = Path(HF_HUB_CACHE) / f"models--{repo_id.replace('/', '--')}"
    if not cache_dir.exists():
        return 0
    freed = 0
    for p in cache_dir.rglob("*"):
        if p.is_symlink() or not p.is_file():
            continue
        try:
            freed += p.stat().st_size
        except OSError:
            pass
    shutil.rmtree(cache_dir, ignore_errors=True)
    return freed


def _resolve_token(cli_token: str | None) -> str | None:
    if cli_token:
        return cli_token
    for env in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        if os.environ.get(env):
            return os.environ[env]
    # Falls through to whatever `huggingface-cli login` cached.
    return None


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Merge two HF models and push private.")
    p.add_argument("repo_a")
    p.add_argument("repo_b")
    p.add_argument(
        "--output",
        default=None,
        help="HF repo to push merged model to (omit if --no-push)",
    )
    p.add_argument(
        "--no-push",
        action="store_true",
        help="Just merge to --workdir; skip the HF upload",
    )
    p.add_argument(
        "--method",
        choices=SUPPORTED_METHODS,
        default="linear",
    )
    p.add_argument("--weight-a", type=float, default=0.5)
    p.add_argument("--weight-b", type=float, default=0.5)
    p.add_argument(
        "--base",
        default=None,
        help="Base model (required for task_arithmetic/ties/dare_ties)",
    )
    p.add_argument(
        "--workdir",
        type=Path,
        default=Path(__file__).parent / "mergekit_out",
    )
    p.add_argument(
        "--dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    p.add_argument(
        "--backend",
        choices=("auto", "mergekit", "tensor"),
        default="auto",
        help=(
            "auto: try mergekit, fall back to tensor backend on MoE/auto-arch failure "
            "(linear/slerp only). mergekit: force mergekit. "
            "tensor: force in-house safetensors-level merger."
        ),
    )
    p.add_argument(
        "--no-check",
        action="store_true",
        help="Skip can_merge compatibility check",
    )
    p.add_argument(
        "--public",
        action="store_true",
        help="Upload as public (default: private)",
    )
    p.add_argument("--token", default=None, help="HF token (else $HF_TOKEN or cached login)")
    p.add_argument(
        "--keep-workdir",
        action="store_true",
        help="Don't delete the local merge output after upload",
    )
    p.add_argument(
        "--keep-cache",
        action="store_true",
        help=(
            "Don't delete the HF hub cache for repo_a / repo_b after a "
            "successful upload (default: cache is purged to free disk)"
        ),
    )
    p.add_argument(
        "--plot",
        default=None,
        help="Optional path to save the compatibility bar chart PNG",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)

    if not args.no_push and not args.output:
        raise SystemExit("--output is required unless --no-push is given")

    # 1) Compatibility gate.
    if not args.no_check:
        report = check_compatibility(args.repo_a, args.repo_b)
        print_report(report)
        if args.plot:
            save_plot(report, args.plot)
            print(f"Wrote compatibility chart -> {args.plot}")
        if not report.mergeable:
            print("\nAborting. Re-run can_merge or pass --no-check to override.")
            return 1
        print()

    if args.workdir.exists():
        shutil.rmtree(args.workdir)
    args.workdir.mkdir(parents=True)

    use_cuda = torch.cuda.is_available()

    # 2) Run merge with the chosen (or auto-selected) backend.
    backend_used = _do_merge(args, use_cuda)
    _ensure_chat_template_jinja(args.workdir, args.repo_a, args.repo_b)
    _ensure_generation_config(args.workdir, args.repo_a, args.repo_b)
    print(f"Merge complete via backend={backend_used}: {args.workdir}")

    # 3) Push.
    if args.no_push:
        print("Skipping upload (--no-push). Merged model left at:")
        print(f"  {args.workdir}")
        return 0

    token = _resolve_token(args.token)
    if token is None:
        print(
            "WARN: no HF token found via --token or $HF_TOKEN; "
            "relying on cached `huggingface-cli login`."
        )
    private = not args.public
    url = _push_to_hub(args.workdir, args.output, private=private, token=token)
    print(f"Uploaded ({'private' if private else 'public'}): {url}")

    # Cleanup runs ONLY after a successful upload.
    if not args.keep_workdir:
        shutil.rmtree(args.workdir, ignore_errors=True)
        print(f"Cleaned up workdir {args.workdir}")
    if not args.keep_cache:
        total = 0
        for repo in (args.repo_a, args.repo_b):
            freed = _purge_hf_cache(repo)
            total += freed
            print(f"Purged HF cache for {repo}: {freed / 1e9:.2f} GB")
        print(f"Total disk reclaimed from HF cache: {total / 1e9:.2f} GB")

    return 0


if __name__ == "__main__":
    sys.exit(main())
