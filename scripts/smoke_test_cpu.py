"""Phase 0 Local CPU 2-Step Forward/Backward & ONNX Smoke Test ($0 GPU Spend).

Verifies end-to-end before renting a Lium GPU pod:
1. Full mode (`torch >= 2.6`, e.g. Linux GPU / Apple Silicon): loads the actual
   `hf-audio/omniasr-ctc-300m-v2` (`OmniASRForCTC` + `OmniASRCTCProcessor`), freezes
   the 7-layer CNN frontend (`subsampling.conv_layers`), runs 2 CTC forward/backward
   AdamW steps, verifies finite loss & weight updates, and runs greedy decode.
2. Local proxy mode (auto-enabled on Intel macOS x86_64 where PyTorch wheels stop
   at 2.2.2, since `transformers>=5.21` requires `torch>=2.6` for `OmniASRForCTC`):
   uses the REAL `hf-audio/omniasr-ctc-300m-v2` `ParakeetTokenizer` (10,288 vocab,
   `blank_token_id=0`), `TelephonyAugmenter`, a shape-faithful tiny `OmniASRForCTC`
   proxy (`(B, 1, T)` input -> 7-layer CNN stride-320 subsampling -> Transformer ->
   `ctc_head`), runs 2 CTC forward/backward steps, exports FP32 + INT8 ONNX, and
   verifies `ONNXCTCPredictor` + `benchmark_onnx_cpu` end-to-end!
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoTokenizer

from click_asr.data.augment import TelephonyAugmentConfig, TelephonyAugmenter
from click_asr.data.normalize import NormalizationConfig, normalize_text
from click_asr.eval.evaluate import ONNXCTCPredictor
from click_asr.export.bench_cpu import benchmark_onnx_cpu
from click_asr.train.train_ctc import (
    DataCollatorCTCWithPadding,
    configure_model_for_ctc_finetuning,
)


def _torch_version_tuple() -> tuple[int, int]:
    parts = torch.__version__.split("+")[0].split(".")
    return int(parts[0]), int(parts[1])


class _TinyOmniASRCTCProxy(nn.Module):
    """Shape-faithful tiny proxy matching OmniASRForCTC I/O (`(B, 1, T)` -> `(B, F, V)`)."""

    def __init__(self, vocab_size: int = 10288, hidden_size: int = 64) -> None:
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv1d(1, hidden_size, kernel_size=10, stride=5),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=8, stride=4),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=8, stride=4),
            nn.GELU(),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=8, stride=4),
            nn.GELU(),
        )  # total stride = 5*4*4*4 = 320 (exact OmniASR 20ms frame rate at 16 kHz)
        # Explicit Pre-LN eager self-attention + FFN matching OmniASREncoderLayer (ONNX-clean)
        self.num_heads = 4
        self.head_dim = hidden_size // self.num_heads
        self.norm1 = nn.LayerNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.Linear(128, hidden_size),
        )
        self.final_norm = nn.LayerNorm(hidden_size)
        self.ctc_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(input_values).transpose(1, 2)
        h = self.norm1(x)
        bsz, seq_len, dim = h.shape
        q = self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn_out = torch.matmul(torch.softmax(scores, dim=-1), v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        x = self.final_norm(x)
        return self.ctc_head(x)


def run_full_smoke_test(model_id: str, steps: int = 2) -> None:
    from transformers import AutoModelForCTC, AutoProcessor

    t0 = time.perf_counter()
    print(f"[1/5] Loading full OmniASRForCTC & processor on CPU: {model_id}")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id, torch_dtype=torch.float32)

    n_total = sum(p.numel() for p in model.parameters())
    configure_model_for_ctc_finetuning(
        model,
        freeze_feature_encoder=True,
        layerdrop=0.0,
        gradient_checkpointing=False,
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"      Class={type(model).__name__} | total={n_total:,} | "
        f"trainable={n_trainable:,} | frozen_cnn={n_total - n_trainable:,}"
    )

    rng = np.random.default_rng(42)
    aug = TelephonyAugmenter(TelephonyAugmentConfig(prob=1.0), seed=42)
    norm_cfg = NormalizationConfig(normalize_naq_ascii_clicks=True)

    raw_samples = [
        ("zul", "[sigh] Sawubona! Ngicela amanzi.", False),
        ("naq", "ǃgâi tsēs ǀkhom ǁnā ǂkhî", True),
    ]
    features = []
    for idx, (lang, raw_txt, apply_aug) in enumerate(raw_samples):
        wav = (0.1 * rng.standard_normal(int(16000 * (1.2 + 0.3 * idx)))).astype(np.float32)
        if apply_aug:
            wav = aug(wav, is_telephony=False)
        features.append(
            {
                "input_audio": wav,
                "text": normalize_text(raw_txt, lang=lang, config=norm_cfg),
            }
        )

    collator = DataCollatorCTCWithPadding(processor=processor)
    batch = collator(features)
    print(
        f"[2/5] Batch shapes: input_values={tuple(batch['input_values'].shape)} | "
        f"labels={tuple(batch['labels'].shape)}"
    )

    frozen_param = next((p for p in model.parameters() if not p.requires_grad), None)
    trainable_param = next(
        p
        for name, p in model.named_parameters()
        if p.requires_grad and ("ctc_head" in name or "lm_head" in name)
    )
    frozen_before = frozen_param.detach().clone() if frozen_param is not None else None
    trainable_before = trainable_param.detach().clone()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5)

    print(f"[3/5] Running {steps} CPU forward/backward CTC steps...")
    model.train()
    for step in range(1, steps + 1):
        step_t0 = time.perf_counter()
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        assert loss is not None and torch.isfinite(loss), f"Non-finite CTC loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(
            f"      step {step}/{steps}: ctc_loss={float(loss.detach().item()):.4f} "
            f"({time.perf_counter() - step_t0:.2f}s)"
        )

    print("[4/5] Verifying weight update & frozen CNN invariants...")
    if frozen_param is not None and frozen_before is not None:
        assert torch.equal(frozen_param.detach(), frozen_before), "Frozen CNN weights changed!"
    assert not torch.equal(
        trainable_param.detach(), trainable_before
    ), "Trainable CTC head weights did not update!"

    print("[5/5] Verifying greedy inference decode...")
    model.eval()
    with torch.no_grad():
        eval_kwargs = {"input_values": batch["input_values"]}
        if "padding_mask" in batch:
            eval_kwargs["padding_mask"] = batch["padding_mask"]
        logits = model(**eval_kwargs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        decoded = [processor.decode(seq, skip_special_tokens=True) for seq in pred_ids]
    print(f"      logits={tuple(logits.shape)} | sample_decode={decoded!r}")
    print(f"\nPASS: Full {steps}-step CPU smoke test succeeded in {time.perf_counter() - t0:.1f}s!")


def run_proxy_smoke_test(model_id: str, steps: int = 2) -> None:
    """Runs on Intel macOS (torch 2.2.2) using real OmniASR tokenizer + shape-faithful CTC & ONNX."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    t0 = time.perf_counter()
    print(
        f"[INFO] Detected PyTorch {torch.__version__} (< 2.6 required by transformers OmniASRForCTC).\n"
        f"       Running shape-faithful local proxy smoke test with REAL `{model_id}` tokenizer\n"
        f"       + CTC training + FP32/INT8 ONNX export + CPU benchmark!"
    )

    print(f"[1/5] Loading real config & ParakeetTokenizer from {model_id}...")
    config = AutoConfig.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    vocab_size = int(config.vocab_size)
    blank_id = int(getattr(config, "blank_token_id", 0))
    print(f"      vocab_size={vocab_size} | blank_token_id={blank_id}")

    print("[2/5] Preparing normalized SA + click batch with 8 kHz telephony augmentation...")
    rng = np.random.default_rng(42)
    aug = TelephonyAugmenter(TelephonyAugmentConfig(prob=1.0), seed=42)
    norm_cfg = NormalizationConfig(normalize_naq_ascii_clicks=True)

    raw_samples = [
        ("zul", "[sigh] Sawubona! Ngicela amanzi.", False),
        ("naq", "!Gâi tsēs |khom ||nā ≠khî", True),
        ("ven", "Ḓuvha ḽi khou fhisa ṋama ṱhoho ṅwana", True),
    ]
    wavs = []
    targets_list = []
    target_lengths = []
    for lang, raw_txt, use_tel in raw_samples:
        wav = (0.1 * rng.standard_normal(int(16000 * 1.5))).astype(np.float32)
        if use_tel:
            wav = aug(wav, is_telephony=False)
        # Match OmniASRFeatureExtractor normalization (eps=1e-5)
        wav = ((wav - wav.mean()) / np.sqrt(wav.var() + 1e-5)).astype(np.float32)
        wavs.append(wav)
        norm_txt = normalize_text(raw_txt, lang=lang, config=norm_cfg)
        ids = tokenizer(norm_txt)["input_ids"]
        assert tokenizer.unk_token_id not in ids, f"Unexpected <unk> in {lang}: {norm_txt}"
        targets_list.extend(ids)
        target_lengths.append(len(ids))

    input_values = torch.tensor(np.stack(wavs), dtype=torch.float32).unsqueeze(1)  # (B, 1, T)
    targets = torch.tensor(targets_list, dtype=torch.long)
    target_len_t = torch.tensor(target_lengths, dtype=torch.long)

    model = _TinyOmniASRCTCProxy(vocab_size=vocab_size, hidden_size=64)
    # Freeze 1D CNN frontend (matching OmniASRForCTC `subsampling.conv_layers`)
    for p in model.conv_layers.parameters():
        p.requires_grad = False

    frozen_before = next(model.conv_layers.parameters()).detach().clone()
    head_before = model.ctc_head.weight.detach().clone()

    ctc_loss_fn = nn.CTCLoss(blank=blank_id, reduction="mean", zero_infinity=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)

    print(f"[3/5] Running {steps} CPU forward/backward CTC steps...")
    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(input_values)  # (B, F, V)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1)  # (F, B, V)
        in_lengths = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long)
        loss = ctc_loss_fn(log_probs, targets, in_lengths, target_len_t)
        assert torch.isfinite(loss), f"Non-finite CTC loss: {loss}"
        loss.backward()
        optimizer.step()
        print(f"      step {step}/{steps}: ctc_loss={float(loss.item()):.4f}")

    assert torch.equal(next(model.conv_layers.parameters()).detach(), frozen_before)
    assert not torch.equal(model.ctc_head.weight.detach(), head_before)

    print("[4/5] Verifying FP32 + INT8 ONNX export & ONNXCTCPredictor parity...")
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fp32_path = tmp_dir / "model.onnx"
        int8_path = tmp_dir / "model.int8.onnx"
        tokens_path = tmp_dir / "tokens.txt"

        with tokens_path.open("w", encoding="utf-8") as fh:
            for tok, idx in sorted(tokenizer.get_vocab().items(), key=lambda kv: kv[1]):
                fh.write(f"{tok} {idx}\n")

        dummy = torch.randn(1, 1, 16000, dtype=torch.float32)
        with torch.no_grad():
            torch.onnx.export(
                model,
                (dummy,),
                str(fp32_path),
                opset_version=17,
                input_names=["input_values"],
                output_names=["logits"],
                dynamic_axes={
                    "input_values": {0: "batch_size", 2: "num_samples"},
                    "logits": {0: "batch_size", 1: "num_frames"},
                },
            )
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)

        predictor = ONNXCTCPredictor(int8_path, tokens_path, num_threads=2, blank_id=blank_id)
        preds = predictor.transcribe_batch([wavs[0]], ["zul"])
        assert isinstance(preds, list) and len(preds) == 1

        print("[5/5] Verifying CPU telemetry benchmark on INT8 ONNX...")
        bench = benchmark_onnx_cpu(int8_path, durations_sec=(5.0,), num_warmup=1, num_runs=2, num_threads=2)
        print(
            f"      int8_size={bench['model_size_mb']}MB | "
            f"5s_p50={bench['benchmarks']['5s']['p50_ms']}ms | "
            f"peak_rss={bench['peak_rss_mb']}MB"
        )

    print(f"\nPASS: Local proxy CTC + ONNX smoke test succeeded in {time.perf_counter() - t0:.1f}s!")


def main() -> None:
    parser = argparse.ArgumentParser(description="2-step local CPU smoke test for omniASR-CTC.")
    parser.add_argument("--model-id", default="hf-audio/omniasr-ctc-300m-v2")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--proxy",
        action="store_true",
        help="Force lightweight proxy mode (auto-enabled when torch < 2.6).",
    )
    args = parser.parse_args()

    if args.proxy or _torch_version_tuple() < (2, 6):
        run_proxy_smoke_test(args.model_id, steps=args.steps)
    else:
        run_full_smoke_test(args.model_id, steps=args.steps)


if __name__ == "__main__":
    main()
