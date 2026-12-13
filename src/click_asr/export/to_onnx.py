"""Export fine-tuned omniASR-CTC checkpoints to FP32 and INT8 ONNX.

Produces artifacts directly compatible with `onnxruntime`, `fast-omniasr`, and
`sherpa-onnx` (`OfflineOmnilingualAsrCtcModelConfig`):
- `model.onnx`       : FP32 dynamic-axis ONNX graph
- `model.int8.onnx`  : Dynamically quantized INT8 ONNX graph (~330-400 MB for 300M)
- `tokens.txt`       : Token-to-ID map (`<token> <id>` per line)
- `export_report.json`: Disk sizes + numerical/greedy parity vs PyTorch
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForCTC, AutoProcessor

logger = logging.getLogger(__name__)


class _CTCLogitsWrapper(torch.nn.Module):
    """Thin wrapper returning raw CTC logits tensor for clean ONNX tracing."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        return self.model(input_values=input_values).logits


def write_tokens_txt(processor: object, output_path: Path) -> int:
    """Write `tokens.txt` (`<token> <id>` per line) and `vocab.json` alongside it."""
    tokenizer = getattr(processor, "tokenizer", processor)
    vocab: dict[str, int] = tokenizer.get_vocab()
    sorted_items = sorted(vocab.items(), key=lambda kv: kv[1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for token, idx in sorted_items:
            fh.write(f"{token} {idx}\n")
    (output_path.parent / "vocab.json").write_text(
        json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return len(sorted_items)


def export_ctc_to_onnx(
    model_id: str,
    output_dir: str | Path,
    *,
    opset: int = 17,
    quantize_int8: bool = True,
    verify: bool = True,
    sample_duration_sec: float = 3.0,
) -> dict[str, object]:
    """Export a Hugging Face CTC checkpoint to FP32 (+ optional INT8) ONNX."""
    import onnxruntime as ort

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "model.onnx"
    int8_path = out_dir / "model.int8.onnx"
    tokens_path = out_dir / "tokens.txt"

    logger.info("Loading checkpoint %s on CPU (FP32, eager attention for clean ONNX)...", model_id)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    model.to("cpu")

    n_tokens = write_tokens_txt(processor, tokens_path)
    logger.info("Wrote %d tokens -> %s", n_tokens, tokens_path)

    wrapper = _CTCLogitsWrapper(model)
    n_samples = int(16000 * sample_duration_sec)
    is_omniasr_3d = getattr(model.config, "model_type", "") == "omniasr_ctc"
    if is_omniasr_3d:
        dummy_input = torch.randn(1, 1, n_samples, dtype=torch.float32)
        input_dyn_axes = {0: "batch_size", 2: "num_samples"}
    else:
        dummy_input = torch.randn(1, n_samples, dtype=torch.float32)
        input_dyn_axes = {0: "batch_size", 1: "num_samples"}

    logger.info("Exporting FP32 ONNX (opset=%d, 3d=%s) -> %s", opset, is_omniasr_3d, fp32_path)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_input,),
            str(fp32_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["input_values"],
            output_names=["logits"],
            dynamic_axes={
                "input_values": input_dyn_axes,
                "logits": {0: "batch_size", 1: "num_frames"},
            },
        )

    report: dict[str, object] = {
        "model_id": model_id,
        "opset": opset,
        "num_tokens": n_tokens,
        "fp32_onnx_path": str(fp32_path),
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
    }

    if quantize_int8:
        logger.info("Quantizing FP32 ONNX -> INT8 (%s)...", int8_path)
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )
        report["int8_onnx_path"] = str(int8_path)
        report["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 2)

    if verify:
        logger.info("Verifying ONNX numerical parity vs PyTorch...")
        with torch.no_grad():
            pt_logits = wrapper(dummy_input).numpy()

        fp32_sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
        fp32_logits = fp32_sess.run(["logits"], {"input_values": dummy_input.numpy()})[0]
        fp32_max_diff = float(np.max(np.abs(pt_logits - fp32_logits)))
        fp32_argmax_match = float(
            np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(fp32_logits, axis=-1))
        )
        report["verify_fp32"] = {
            "max_abs_diff": round(fp32_max_diff, 6),
            "frame_argmax_agreement": round(fp32_argmax_match, 6),
        }

        if quantize_int8:
            int8_sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
            int8_logits = int8_sess.run(["logits"], {"input_values": dummy_input.numpy()})[0]
            int8_max_diff = float(np.max(np.abs(pt_logits - int8_logits)))
            int8_argmax_match = float(
                np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(int8_logits, axis=-1))
            )
            report["verify_int8"] = {
                "max_abs_diff": round(int8_max_diff, 6),
                "frame_argmax_agreement": round(int8_argmax_match, 6),
            }

    report_path = out_dir / "export_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Export complete. Report -> %s", report_path)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export omniASR-CTC checkpoint to FP32 + INT8 ONNX.")
    parser.add_argument("--model-id", required=True, help="Local checkpoint path or HF model ID.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-int8", action="store_true", help="Skip INT8 dynamic quantization.")
    parser.add_argument("--no-verify", action="store_true", help="Skip PyTorch parity check.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    report = export_ctc_to_onnx(
        args.model_id,
        args.output_dir,
        opset=args.opset,
        quantize_int8=not args.no_int8,
        verify=not args.no_verify,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
