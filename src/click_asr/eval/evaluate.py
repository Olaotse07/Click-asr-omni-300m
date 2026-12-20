"""Unified evaluation runner for PyTorch CTC, Whisper baselines, and ONNX CTC models.

Produces:
- Structured JSON report (overall, macro, per-language, Click-CER, 8kHz telephony)
- GitHub Markdown table ready for README / HF Model Card
- Optional per-utterance predictions JSONL for Phase 4 failure-mode error audits
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf
from tqdm import tqdm

from click_asr import canonicalize_lang
from click_asr.data.augment import resample_audio
from click_asr.data.normalize import NormalizationConfig
from click_asr.data.splits import ManifestRecord, read_manifest
from click_asr.eval.metrics import evaluate_predictions, format_eval_markdown

logger = logging.getLogger(__name__)


class ASRPredictor(Protocol):
    """Protocol shared across PyTorch CTC, Whisper, and ONNX Runtime evaluators."""

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        langs: list[str],
    ) -> list[str]: ...


def load_audio_16k(audio_path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Load an audio file as 1D float32 mono at `target_sr`."""
    audio, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if sr != target_sr:
        audio = resample_audio(audio, sr, target_sr)
    return np.asarray(audio, dtype=np.float32)


class PyTorchCTCPredictor:
    """Greedy CTC evaluator for `omniASR-CTC-*` and `Wav2Vec2ForCTC` checkpoints."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch = torch
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = torch.device(device)

        if dtype == "auto":
            torch_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        elif dtype == "bf16":
            torch_dtype = torch.bfloat16
        elif dtype == "fp16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        self.torch_dtype = torch_dtype

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForCTC.from_pretrained(model_id, torch_dtype=torch_dtype)
        self.model.to(self.device)
        self.model.eval()

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        langs: list[str],
    ) -> list[str]:
        del langs  # CTC models are language-agnostic
        inputs = self.processor(
            waveforms,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs["input_values"].to(device=self.device, dtype=self.torch_dtype)
        forward_kwargs: dict[str, Any] = {"input_values": input_values}
        if "padding_mask" in inputs and inputs["padding_mask"] is not None:
            forward_kwargs["padding_mask"] = inputs["padding_mask"].to(device=self.device)
        elif "attention_mask" in inputs and inputs["attention_mask"] is not None:
            forward_kwargs["attention_mask"] = inputs["attention_mask"].to(device=self.device)

        with self.torch.inference_mode():
            if hasattr(self.model, "generate") and "padding_mask" in forward_kwargs:
                pred_ids = self.model.generate(**forward_kwargs)
            else:
                outputs = self.model(**forward_kwargs)
                pred_ids = self.torch.argmax(outputs.logits, dim=-1)

        if hasattr(self.processor, "batch_decode"):
            return self.processor.batch_decode(pred_ids, skip_special_tokens=True)
        return [self.processor.decode(seq, skip_special_tokens=True) for seq in pred_ids]


class WhisperBaselinePredictor:
    """Evaluator for Whisper baselines (including `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo`).

    Includes compatibility handling for checkpoints whose tokenizer config triggers
    `extra_special_tokens` validation differences across `transformers` versions.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str | None = None,
        dtype: str = "auto",
    ) -> None:
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if dtype == "auto":
            torch_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        elif dtype == "bf16":
            torch_dtype = torch.bfloat16
        elif dtype == "fp16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32
        self.torch_dtype = torch_dtype

        try:
            self.processor = WhisperProcessor.from_pretrained(model_id)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "WhisperProcessor hit config mismatch (%s); retrying with tokenizer fallback.",
                exc,
            )
            from transformers import WhisperFeatureExtractor, WhisperTokenizer

            fe = WhisperFeatureExtractor.from_pretrained(model_id)
            tok = WhisperTokenizer.from_pretrained(model_id, extra_special_tokens=None)
            self.processor = WhisperProcessor(feature_extractor=fe, tokenizer=tok)

        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch_dtype
        )
        self.model.to(self.device)
        self.model.eval()

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        langs: list[str],
    ) -> list[str]:
        del langs
        inputs = self.processor(
            waveforms,
            sampling_rate=16000,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        )
        input_features = inputs["input_features"].to(device=self.device, dtype=self.torch_dtype)
        with self.torch.inference_mode():
            generated_ids = self.model.generate(
                input_features,
                task="transcribe",
                max_new_tokens=256,
            )
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)


class ONNXCTCPredictor:
    """Standalone CPU ONNX Runtime CTC predictor (zero PyTorch required at inference)."""

    def __init__(
        self,
        onnx_path: str | Path,
        tokens_path: str | Path,
        *,
        num_threads: int = 4,
        blank_id: int = 0,
        word_delimiter: str | None = None,
        beam_width: int = 1,
        token_top_k: int = 10,
        lm_path: str | Path | None = None,
        lm_alpha: float = 0.15,
        lm_beta: float = 2.4,
        apply_itn_post: bool = False,
    ) -> None:
        import onnxruntime as ort

        from click_asr.eval.beam_decode import load_ngram_lm

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_rank = len(self.session.get_inputs()[0].shape)
        self.output_name = self.session.get_outputs()[0].name
        self.blank_id = blank_id
        self.word_delimiter = word_delimiter
        self.id_to_token = self._load_tokens(tokens_path)
        self.beam_width = max(1, int(beam_width))
        self.token_top_k = max(1, int(token_top_k))
        self.lm = load_ngram_lm(lm_path)
        self.lm_alpha = lm_alpha
        self.lm_beta = lm_beta
        self.apply_itn_post = apply_itn_post

    @staticmethod
    def _load_tokens(tokens_path: str | Path) -> dict[int, str]:
        id_to_tok: dict[int, str] = {}
        with Path(tokens_path).open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    id_to_tok[int(parts[1])] = parts[0]
                else:
                    id_to_tok[idx] = line
        return id_to_tok

    @staticmethod
    def _normalize_waveform(wav: np.ndarray) -> np.ndarray:
        """Zero-mean unit-variance normalization matching OmniASRFeatureExtractor (eps=1e-5)."""
        mean = float(np.mean(wav))
        var = float(np.var(wav))
        return ((wav - mean) / np.sqrt(var + 1e-5)).astype(np.float32)

    def _ctc_greedy_decode(self, token_ids: np.ndarray) -> str:
        """Collapse repeated tokens and remove CTC blank / special tokens."""
        specials = {"<pad>", "<s>", "</s>", "<unk>", "<blk>"}
        chars: list[str] = []
        prev_id = -1
        for tid in token_ids.tolist():
            if tid == prev_id:
                continue
            prev_id = tid
            if tid == self.blank_id:
                continue
            tok = self.id_to_token.get(tid, "")
            if tok in specials:
                continue
            chars.append(" " if (self.word_delimiter and tok == self.word_delimiter) else tok)
        return "".join(chars).replace("▁", " ").strip()

    def infer_logits(self, wav: np.ndarray) -> np.ndarray:
        """Run a single waveform through ONNX Runtime and return frame logits ``(T, V)``."""
        norm_wav = self._normalize_waveform(wav)
        inp = norm_wav[None, None, :] if self.input_rank == 3 else norm_wav[None, :]
        return self.session.run([self.output_name], {self.input_name: inp})[0][0]

    def decode_logits(self, logits: np.ndarray, *, lang: str | None = None) -> str:
        """Decode frame logits using greedy argmax or prefix beam search (+ optional LM & ITN)."""
        from click_asr.eval.beam_decode import ctc_prefix_beam_decode
        from click_asr.eval.itn import apply_itn

        if self.beam_width > 1 or self.lm is not None:
            text = ctc_prefix_beam_decode(
                logits,
                self.id_to_token,
                blank_id=self.blank_id,
                space_token=self.word_delimiter or " ",
                beam_width=max(self.beam_width, 8),
                token_top_k=self.token_top_k,
                lm=self.lm,
                lm_alpha=self.lm_alpha,
                lm_beta=self.lm_beta,
            )
        else:
            pred_ids = np.argmax(logits, axis=-1)
            text = self._ctc_greedy_decode(pred_ids)
        if self.apply_itn_post:
            text = apply_itn(text, lang=lang)
        return text

    def transcribe_batch(
        self,
        waveforms: list[np.ndarray],
        langs: list[str],
    ) -> list[str]:
        # Run utterance-by-utterance on CPU to avoid unnecessary padding compute
        return [
            self.decode_logits(self.infer_logits(wav), lang=lang)
            for wav, lang in zip(waveforms, langs, strict=True)
        ]


def run_evaluation(
    predictor: ASRPredictor,
    records: list[ManifestRecord],
    *,
    batch_size: int = 8,
    norm_config: NormalizationConfig | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batched inference over manifest records and compute full evaluation report."""
    references: list[str] = []
    hypotheses: list[str] = []
    langs: list[str] = []
    telephony_flags: list[bool] = []
    prediction_rows: list[dict[str, Any]] = []

    total_audio_sec = 0.0
    t0 = time.perf_counter()

    for start in tqdm(range(0, len(records), batch_size), desc="Evaluating"):
        batch = records[start : start + batch_size]
        wavs = [load_audio_16k(r.audio_path) for r in batch]
        batch_langs = [r.lang for r in batch]
        total_audio_sec += sum(w.shape[0] / 16000.0 for w in wavs)

        preds = predictor.transcribe_batch(wavs, batch_langs)
        for rec, pred in zip(batch, preds, strict=True):
            references.append(rec.text)
            hypotheses.append(pred)
            langs.append(rec.lang)
            telephony_flags.append(rec.is_telephony)
            prediction_rows.append(
                {
                    "id": rec.id,
                    "lang": rec.lang,
                    "dataset": rec.dataset,
                    "speaker_id": rec.speaker_id,
                    "is_telephony": rec.is_telephony,
                    "duration_sec": rec.duration_sec,
                    "reference": rec.text,
                    "hypothesis": pred,
                }
            )

    elapsed_sec = time.perf_counter() - t0
    report = evaluate_predictions(
        references,
        hypotheses,
        langs,
        is_telephony=telephony_flags,
        norm_config=norm_config,
    )
    report["runtime"] = {
        "total_audio_sec": round(total_audio_sec, 2),
        "elapsed_sec": round(elapsed_sec, 2),
        "rtf": round(elapsed_sec / max(total_audio_sec, 1e-6), 5),
    }
    return report, prediction_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CTC, Whisper, or ONNX ASR models.")
    parser.add_argument("--manifest", required=True, type=Path, help="Input JSONL test manifest.")
    parser.add_argument(
        "--backend",
        choices=["ctc", "whisper", "onnx"],
        default="ctc",
        help="Inference backend.",
    )
    parser.add_argument("--model-id", required=True, help="HF model ID, local checkpoint, or ONNX file.")
    parser.add_argument("--tokens", type=Path, default=None, help="tokens.txt path (required for onnx).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda | mps | cpu (auto if omitted).")
    parser.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--langs", nargs="*", default=None, help="Optional subset of ISO 639-3 langs.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max utterances for quick checks.")
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--save-predictions", type=Path, default=None)
    parser.add_argument("--title", default=None, help="Title for Markdown report.")
    parser.add_argument("--beam-width", type=int, default=1, help="CTC prefix beam width (ONNX).")
    parser.add_argument("--token-top-k", type=int, default=10, help="Top tokens/frame for beam search.")
    parser.add_argument("--lm-path", type=Path, default=None, help="Optional .json.gz or KenLM file.")
    parser.add_argument("--lm-alpha", type=float, default=0.15, help="LM weight.")
    parser.add_argument("--lm-beta", type=float, default=2.4, help="Word insertion bonus.")
    parser.add_argument("--itn", action="store_true", help="Apply lightweight English number ITN.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    records = read_manifest(args.manifest)
    if args.langs:
        allowed = {canonicalize_lang(x) for x in args.langs}
        records = [r for r in records if r.lang in allowed]
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise SystemExit("No records matched the provided manifest / filters.")

    if args.backend == "ctc":
        predictor: ASRPredictor = PyTorchCTCPredictor(
            args.model_id, device=args.device, dtype=args.dtype
        )
    elif args.backend == "whisper":
        predictor = WhisperBaselinePredictor(args.model_id, device=args.device, dtype=args.dtype)
    else:
        if args.tokens is None:
            raise SystemExit("--tokens is required when --backend onnx")
        predictor = ONNXCTCPredictor(
            args.model_id,
            args.tokens,
            beam_width=args.beam_width,
            token_top_k=args.token_top_k,
            lm_path=args.lm_path,
            lm_alpha=args.lm_alpha,
            lm_beta=args.lm_beta,
            apply_itn_post=args.itn,
        )

    report, pred_rows = run_evaluation(predictor, records, batch_size=args.batch_size)
    report["model_id"] = args.model_id
    report["backend"] = args.backend
    report["manifest"] = str(args.manifest)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved evaluation JSON -> %s", args.output_json)

    title = args.title or f"{args.model_id} ({args.backend})"
    md = format_eval_markdown(report, title=title)
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")
        logger.info("Saved evaluation Markdown -> %s", args.output_md)
    print(md)

    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("w", encoding="utf-8") as fh:
            for row in pred_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("Saved %d predictions -> %s", len(pred_rows), args.save_predictions)


if __name__ == "__main__":
    main()
