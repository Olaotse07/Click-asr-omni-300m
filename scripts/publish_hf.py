"""Publish clean Apache-2.0 model weights, INT8 ONNX bundle, LM, and model card to HF."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

PYTORCH_FILES: tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

ONNX_FILES: tuple[str, ...] = (
    "model.int8.onnx",
    "tokens.txt",
    "vocab.json",
    "export_report.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish click-asr-omni-300m v1.1 to Hugging Face.")
    parser.add_argument("--repo-id", default="Olaotse07/click-asr-omni-300m")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("checkpoints/stage3_v1.1_calibrated/best_model"),
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("onnx_exports/click-asr-omni-300m-v1.1"),
    )
    parser.add_argument(
        "--lm-path",
        type=Path,
        default=Path("lm/sa_multilingual_3gram.json.gz"),
    )
    parser.add_argument("--model-card", type=Path, default=Path("MODEL_CARD.md"))
    parser.add_argument("--private", action="store_true", help="Create private repo (default: public).")
    args = parser.parse_args()

    api = HfApi()
    url = api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    print(f"Target repo ready: {url}", flush=True)

    uploads: list[tuple[Path, str]] = [(args.model_card, "README.md")]
    for fname in PYTORCH_FILES:
        src = args.model_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required PyTorch artifact: {src}")
        uploads.append((src, fname))

    for fname in ONNX_FILES:
        src = args.onnx_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required ONNX artifact: {src}")
        uploads.append((src, f"onnx/{fname}"))

    if args.lm_path and args.lm_path.exists():
        uploads.append((args.lm_path, f"lm/{args.lm_path.name}"))

    operations: list[CommitOperationAdd] = []
    for local_path, path_in_repo in uploads:
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"Staging {local_path} -> {path_in_repo} ({size_mb:.2f} MB)", flush=True)
        operations.append(
            CommitOperationAdd(
                path_in_repo=path_in_repo,
                path_or_fileobj=str(local_path),
            )
        )

    print(f"Uploading {len(operations)} files in a single atomic commit...", flush=True)
    commit_info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=operations,
        commit_message="Release click-asr-omni-300m v1.1 (PyTorch + INT8 ONNX + SA 3-gram LM + Model Card)",
    )
    print(f"Commit published: {commit_info.commit_url}", flush=True)

    info = api.model_info(args.repo_id, files_metadata=True)
    print(f"\n=== VERIFIED LIVE REPO: https://huggingface.co/{args.repo_id} (private={info.private}) ===")
    for s in info.siblings:
        sz = f"{(s.size or 0) / (1024 * 1024):.2f} MB"
        print(f"  {s.rfilename:<36} {sz:>10}")


if __name__ == "__main__":
    main()
