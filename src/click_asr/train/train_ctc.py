"""Resumable, crash-proof CTC fine-tuning loop for omniASR-CTC models.

Supports both:
- Stage 1 (`configs/stage1_click_anchor.yaml`): 5 click languages from basis-click-speech
- Stage 2 (`configs/stage2_sa13_telephony.yaml`): All 13 Southern African languages with
  temperature-balanced sampling (`alpha=0.5`) and on-the-fly 8 kHz telephony augmentation

Designed for ephemeral Lium GPU pods:
- `bf16` + `gradient_checkpointing` + frozen CNN feature encoder
- `save_total_limit=2` locally + automatic `push_to_hub` on every new best dev CER
- Deterministic resume via `--resume-from-checkpoint`
"""

from __future__ import annotations

import argparse
import inspect
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset, WeightedRandomSampler
from transformers import (
    AutoModelForCTC,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    set_seed,
)

from click_asr.data.augment import TelephonyAugmentConfig, TelephonyAugmenter
from click_asr.data.normalize import NormalizationConfig, normalize_text
from click_asr.data.splits import (
    ManifestRecord,
    read_manifest,
    temperature_sample_weights,
)
from click_asr.eval.evaluate import load_audio_16k
from click_asr.eval.metrics import evaluate_predictions

logger = logging.getLogger(__name__)


class ManifestASRDataset(Dataset):
    """Lazily loads 16 kHz waveforms from a JSONL manifest with optional telephony aug."""

    def __init__(
        self,
        records: list[ManifestRecord],
        *,
        sample_rate: int = 16000,
        augmenter: TelephonyAugmenter | None = None,
        norm_config: NormalizationConfig | None = None,
    ) -> None:
        self.records = records
        self.sample_rate = sample_rate
        self.augmenter = augmenter
        self.norm_config = norm_config or NormalizationConfig()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        wav = load_audio_16k(rec.audio_path, target_sr=self.sample_rate)
        if self.augmenter is not None:
            wav = self.augmenter(wav, is_telephony=rec.is_telephony)
        text = normalize_text(rec.text, lang=rec.lang, config=self.norm_config)
        return {
            "input_audio": wav,
            "text": text,
            "lang": rec.lang,
            "is_telephony": rec.is_telephony,
            "duration_sec": rec.duration_sec,
        }


@dataclass
class DataCollatorCTCWithPadding:
    """Pads raw waveforms and CTC target token IDs cleanly for variable-length batches."""

    processor: Any
    sample_rate: int = 16000
    padding: bool | str = True

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        audios = [f["input_audio"] for f in features]
        texts = [f["text"] for f in features]

        # Native OmniASRCTCProcessor builds `input_values` (B, 1, T), `padding_mask` (B, T),
        # and `-100`-masked `labels` in a single call.
        if type(self.processor).__name__ == "OmniASRCTCProcessor":
            batch = self.processor(
                audio=audios,
                text=texts,
                sampling_rate=self.sample_rate,
                padding=self.padding,
                return_tensors="pt",
            )
            return dict(batch)

        # Fallback for Wav2Vec2Processor / legacy CTC processors
        batch = self.processor(
            audios,
            sampling_rate=self.sample_rate,
            padding=self.padding,
            return_tensors="pt",
        )
        labels_batch = self.processor(
            text=texts,
            padding=self.padding,
            return_tensors="pt",
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1), -100
        )
        batch["labels"] = labels
        return dict(batch)


class TemperatureBalancedCTCTrainer(Trainer):
    """HF Trainer with optional temperature-balanced multilingual WeightedRandomSampler."""

    def __init__(
        self,
        *args: Any,
        sample_weights: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._sample_weights = sample_weights

    def _get_train_sampler(self, train_dataset: Dataset | None = None) -> Any:
        ds = train_dataset if train_dataset is not None else self.train_dataset
        if self._sample_weights is not None and ds is not None:
            weights = torch.as_tensor(self._sample_weights, dtype=torch.double)
            return WeightedRandomSampler(
                weights=weights,
                num_samples=len(weights),
                replacement=True,
            )
        return super()._get_train_sampler(ds)


def build_utterance_sampling_weights(
    records: list[ManifestRecord],
    *,
    alpha: float = 0.5,
) -> list[float]:
    """Convert per-language hours into per-utterance sampling weights (`p_lang ∝ h_lang^alpha`)."""
    lang_hours: dict[str, float] = defaultdict(float)
    lang_counts: dict[str, int] = defaultdict(int)
    for rec in records:
        lang_hours[rec.lang] += rec.duration_sec / 3600.0
        lang_counts[rec.lang] += 1

    lang_probs = temperature_sample_weights(dict(lang_hours), alpha=alpha)
    # Weight each utterance so the sum of weights in language L equals lang_probs[L]
    return [lang_probs[rec.lang] / max(lang_counts[rec.lang], 1) for rec in records]


def configure_model_for_ctc_finetuning(
    model: torch.nn.Module,
    *,
    freeze_feature_encoder: bool = True,
    mask_time_prob: float | None = None,
    mask_feature_prob: float | None = None,
    layerdrop: float | None = None,
    ctc_loss_reduction: str = "mean",
    ctc_zero_infinity: bool = True,
    gradient_checkpointing: bool = True,
) -> None:
    """Apply CTC stability & regularization settings across Wav2Vec2/OmniASR configs."""
    cfg = model.config

    if hasattr(cfg, "ctc_loss_reduction"):
        cfg.ctc_loss_reduction = ctc_loss_reduction
    if hasattr(cfg, "ctc_zero_infinity"):
        cfg.ctc_zero_infinity = ctc_zero_infinity

    # SpecAugment & LayerDrop may live on top-level config or `audio_config`
    targets = [cfg]
    if hasattr(cfg, "audio_config") and cfg.audio_config is not None:
        targets.append(cfg.audio_config)

    for target_cfg in targets:
        if mask_time_prob is not None and hasattr(target_cfg, "mask_time_prob"):
            target_cfg.mask_time_prob = mask_time_prob
        if mask_feature_prob is not None and hasattr(target_cfg, "mask_feature_prob"):
            target_cfg.mask_feature_prob = mask_feature_prob
        if layerdrop is not None and hasattr(target_cfg, "layerdrop"):
            target_cfg.layerdrop = layerdrop

    if freeze_feature_encoder:
        if hasattr(model, "freeze_feature_encoder"):
            model.freeze_feature_encoder()
        elif hasattr(model, "freeze_feature_extractor"):
            model.freeze_feature_extractor()
        elif (
            hasattr(model, "model")
            and hasattr(model.model, "audio_tower")
            and hasattr(model.model.audio_tower, "subsampling")
            and hasattr(model.model.audio_tower.subsampling, "conv_layers")
        ):
            # Native OmniASRForCTC 7-layer 1D CNN frontend
            for param in model.model.audio_tower.subsampling.conv_layers.parameters():
                param.requires_grad = False
            logger.info("Froze OmniASRForCTC 7-layer CNN frontend (`subsampling.conv_layers`).")
        else:
            logger.warning("Could not locate CNN feature encoder to freeze.")

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()


def filter_records_by_duration(
    records: list[ManifestRecord],
    *,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 20.0,
) -> list[ManifestRecord]:
    return [
        r
        for r in records
        if min_duration_sec <= r.duration_sec <= max_duration_sec and r.text.strip()
    ]


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_training(
    cfg: dict[str, Any],
    *,
    resume_from_checkpoint: str | None = None,
    max_steps_override: int | None = None,
) -> dict[str, Any]:
    """Execute CTC fine-tuning from a validated YAML configuration dict."""
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    aug_cfg_dict = cfg.get("augmentation", {})

    model_id = str(model_cfg["model_id"])
    output_dir = Path(str(train_cfg["output_dir"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processor and model: %s", model_id)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForCTC.from_pretrained(model_id)

    configure_model_for_ctc_finetuning(
        model,
        freeze_feature_encoder=bool(model_cfg.get("freeze_feature_encoder", True)),
        mask_time_prob=model_cfg.get("mask_time_prob"),
        mask_feature_prob=model_cfg.get("mask_feature_prob"),
        layerdrop=model_cfg.get("layerdrop"),
        ctc_loss_reduction=str(model_cfg.get("ctc_loss_reduction", "mean")),
        ctc_zero_infinity=bool(model_cfg.get("ctc_zero_infinity", True)),
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", True)),
    )

    min_dur = float(data_cfg.get("min_duration_sec", 0.5))
    max_dur = float(data_cfg.get("max_duration_sec", 20.0))

    train_records = filter_records_by_duration(
        read_manifest(data_cfg["train_manifest"]),
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
    )
    dev_records = filter_records_by_duration(
        read_manifest(data_cfg["dev_manifest"]),
        min_duration_sec=min_dur,
        max_duration_sec=max_dur,
    )
    if not train_records or not dev_records:
        raise ValueError(
            f"Empty dataset after duration filter: train={len(train_records)}, dev={len(dev_records)}"
        )

    logger.info(
        "Loaded manifests: train=%d utterances (%.2fh), dev=%d utterances (%.2fh)",
        len(train_records),
        sum(r.duration_sec for r in train_records) / 3600.0,
        len(dev_records),
        sum(r.duration_sec for r in dev_records) / 3600.0,
    )

    norm_cfg = NormalizationConfig(
        normalize_naq_ascii_clicks=bool(data_cfg.get("normalize_naq_ascii_clicks", False))
    )

    augmenter: TelephonyAugmenter | None = None
    tel_prob = float(aug_cfg_dict.get("telephony_prob", 0.0))
    if tel_prob > 0.0:
        tel_cfg = TelephonyAugmentConfig(
            prob=tel_prob,
            snr_db_min=float(aug_cfg_dict.get("snr_db_min", 10.0)),
            snr_db_max=float(aug_cfg_dict.get("snr_db_max", 25.0)),
            apply_mulaw=bool(aug_cfg_dict.get("apply_mulaw", True)),
            apply_bandpass=bool(aug_cfg_dict.get("apply_bandpass", True)),
        )
        augmenter = TelephonyAugmenter(config=tel_cfg, seed=seed)
        logger.info("Enabled Stage 2 telephony augmentation (p=%.2f)", tel_prob)

    train_ds = ManifestASRDataset(train_records, augmenter=augmenter, norm_config=norm_cfg)
    dev_ds = ManifestASRDataset(dev_records, augmenter=None, norm_config=norm_cfg)

    temp_alpha = data_cfg.get("temperature_alpha")
    sample_weights: list[float] | None = None
    if temp_alpha is not None:
        sample_weights = build_utterance_sampling_weights(
            train_records, alpha=float(temp_alpha)
        )
        logger.info("Enabled temperature-balanced sampling (alpha=%.2f)", float(temp_alpha))

    dev_langs = [r.lang for r in dev_records]
    dev_tel = [r.is_telephony for r in dev_records]
    pad_id = getattr(processor.tokenizer, "pad_token_id", 0) or 0

    def _preprocess_logits_for_metrics(logits: Any, labels: Any) -> torch.Tensor:
        del labels
        if isinstance(logits, tuple):
            logits = logits[0]
        return torch.argmax(logits, dim=-1)

    def _decode_batch(token_ids: np.ndarray, *, group_tokens: bool) -> list[str]:
        if hasattr(processor, "batch_decode"):
            return processor.batch_decode(
                token_ids, skip_special_tokens=True, group_tokens=group_tokens
            )
        return [
            processor.decode(seq, skip_special_tokens=True, group_tokens=group_tokens)
            for seq in token_ids
        ]

    def compute_metrics(pred: Any) -> dict[str, float]:
        preds = pred.predictions
        if isinstance(preds, tuple):
            preds = preds[0]
        pred_ids = np.argmax(preds, axis=-1) if preds.ndim == 3 else preds
        # Trainer pads variable-length eval batches with -100; replace before decoding.
        pred_ids = np.where(pred_ids != -100, pred_ids, pad_id)
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, pad_id)
        pred_str = _decode_batch(pred_ids, group_tokens=True)
        label_str = _decode_batch(label_ids, group_tokens=False)

        report = evaluate_predictions(
            label_str,
            pred_str,
            dev_langs[: len(label_str)],
            is_telephony=dev_tel[: len(label_str)],
            norm_config=norm_cfg,
        )
        overall: dict[str, Any] = report["overall"]  # type: ignore[assignment]
        macro: dict[str, Any] = report["macro"]  # type: ignore[assignment]
        out: dict[str, float] = {
            "wer": float(overall["wer"]),
            "cer": float(overall["cer"]),
            "macro_wer": float(macro["macro_wer"]),
            "macro_cer": float(macro["macro_cer"]),
        }
        if macro.get("macro_click_cluster_cer") is not None:
            out["macro_click_cer"] = float(macro["macro_click_cluster_cer"])
        if "telephony_8k" in report:
            tel_rep: dict[str, Any] = report["telephony_8k"]  # type: ignore[assignment]
            out["telephony_cer"] = float(tel_rep["cer"])
        return out

    # Support transformers 5.x (`eval_strategy`, float `warmup_steps`) and legacy 4.x kwargs
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
    warmup_key = "warmup_ratio" if "warmup_ratio" in ta_sig else "warmup_steps"
    hub_model_id = train_cfg.get("hub_model_id")

    use_bf16 = bool(train_cfg.get("bf16", True)) and torch.cuda.is_available()
    use_fp16 = bool(train_cfg.get("fp16", False)) and torch.cuda.is_available() and not use_bf16

    ta_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": int(train_cfg.get("per_device_train_batch_size", 8)),
        "per_device_eval_batch_size": int(train_cfg.get("per_device_eval_batch_size", 8)),
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 4)),
        "learning_rate": float(train_cfg.get("learning_rate", 3e-5)),
        "weight_decay": float(train_cfg.get("weight_decay", 0.01)),
        warmup_key: float(train_cfg.get("warmup_ratio", 0.10)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 4.0)),
        "max_steps": int(max_steps_override) if max_steps_override is not None else int(train_cfg.get("max_steps", -1)),
        "bf16": use_bf16,
        "fp16": use_fp16,
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
        "logging_steps": int(train_cfg.get("logging_steps", 50)),
        eval_key: str(train_cfg.get("eval_strategy", "steps")),
        "eval_steps": int(train_cfg.get("eval_steps", 500)),
        "save_strategy": str(train_cfg.get("save_strategy", "steps")),
        "save_steps": int(train_cfg.get("save_steps", 500)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 2)),
        "load_best_model_at_end": True,
        "metric_for_best_model": str(train_cfg.get("metric_for_best_model", "macro_cer")),
        "greater_is_better": False,
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 4)),
        "remove_unused_columns": False,
        "report_to": train_cfg.get("report_to", ["none"]),
        "seed": seed,
    }
    if hub_model_id:
        ta_kwargs.update(
            {
                "push_to_hub": True,
                "hub_model_id": str(hub_model_id),
                "hub_private_repo": bool(train_cfg.get("hub_private_repo", True)),
                "hub_strategy": "checkpoint",
            }
        )

    training_args = TrainingArguments(**ta_kwargs)
    collator = DataCollatorCTCWithPadding(processor=processor)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": dev_ds,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
        "preprocess_logits_for_metrics": _preprocess_logits_for_metrics,
        "sample_weights": sample_weights,
    }
    trainer_sig = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = processor
    else:
        trainer_kwargs["tokenizer"] = processor.feature_extractor

    trainer = TemperatureBalancedCTCTrainer(**trainer_kwargs)

    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    metrics = dict(train_result.metrics)
    eval_metrics = trainer.evaluate()
    metrics.update({f"final_{k}": v for k, v in eval_metrics.items()})

    best_dir = output_dir / "best_model"
    trainer.save_model(str(best_dir))
    processor.save_pretrained(str(best_dir))
    (output_dir / "train_summary.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    logger.info("Training complete. Best checkpoint saved -> %s", best_dir)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train omniASR-CTC on Southern African languages.")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML training config.")
    parser.add_argument("--resume-from-checkpoint", default=None, help="Checkpoint dir to resume.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max_steps override.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    cfg = load_yaml_config(args.config)
    run_training(
        cfg,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_steps_override=args.max_steps,
    )


if __name__ == "__main__":
    main()
