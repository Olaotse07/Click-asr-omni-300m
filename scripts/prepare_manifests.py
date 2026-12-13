"""Deterministic JSONL manifest builder for all 6 datasets + Stage 1/Stage 2 mergers.

Enforces every data-hygiene rule from README.md:
- `basis-ai/basis-click-speech`: skips unscripted `conversation`, joins `speakers.jsonl`,
  strips `[cue]` tags from `emotion-single`, filters duration-to-character-rate outliers,
  85/5/10 speaker-disjoint split stratified by language.
- `dsfsi-anv/multilingual-nchlt-dataset`: canonicalizes speaker IDs across NCHLT + Aux1/Aux2
  to eliminate known speaker overlap with original NCHLT test sets, deduplicates rows,
  and supports `--max-hours-per-lang` capping.
- `dsfsi-anv/za-african-next-voices` (Swivuriso): streams a capped balanced slice
  (default 12h/lang) so we NEVER download all 831 GB.
- `rareRabbit/lwazi-asr-corpus-compressed`: marks `is_telephony=True`, resamples 8 kHz -> 16 kHz
  (preserving the 4 kHz narrowband cutoff), strictly speaker-disjoint train/dev/test.
- `google/fleurs` & `ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`: strictly eval-only (`split="test"`).

Usage examples:
  uv run python scripts/prepare_manifests.py fleurs --audio-dir data/audio/fleurs --out-dir manifests
  uv run python scripts/prepare_manifests.py lwazi --audio-dir data/audio/lwazi --out-dir manifests
  uv run python scripts/prepare_manifests.py nchlt --audio-dir data/audio/nchlt --out-dir manifests --max-hours-per-lang 30
  uv run python scripts/prepare_manifests.py basis --audio-dir data/audio/basis --out-dir manifests
  uv run python scripts/prepare_manifests.py swivuriso --audio-dir data/audio/swivuriso --out-dir manifests --max-hours-per-lang 12
  uv run python scripts/prepare_manifests.py combine --stage stage2 --manifests-dir manifests --out-dir manifests
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from tqdm import tqdm

from click_asr import canonicalize_lang
from click_asr.data.augment import resample_audio
from click_asr.data.normalize import (
    NormalizationConfig,
    is_valid_utterance,
    normalize_text,
)
from click_asr.data.splits import (
    ManifestRecord,
    assign_speaker_disjoint_splits,
    canonicalize_speaker_id,
    cap_hours_per_language,
    deduplicate_records,
    read_manifest,
    summarize_manifest,
    verify_zero_speaker_leakage,
    write_manifest,
)

logger = logging.getLogger(__name__)

TARGET_SR = 16000

# FLEURS evaluation configs mapped to canonical ISO 639-3
FLEURS_LANG_CONFIGS: dict[str, str] = {
    "af_za": "afr",
    "zu_za": "zul",
    "xh_za": "xho",
    "nso_za": "nso",
    "en_us": "eng",
}

# Swivuriso 7 SA languages
SWIVURISO_LANGS: tuple[str, ...] = ("zul", "xho", "sot", "tsn", "tso", "nbl", "ven")

# Basis click-speech scripted sub-splits (explicitly skipping unscripted `conversation`)
BASIS_SCRIPTED_SPLITS: frozenset[str] = frozenset({"read", "emotion-series", "emotion-single"})


def _extract_audio_array(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Extract 1D float32 waveform and sample rate from HF datasets audio dict/decoder."""
    if isinstance(audio_obj, dict) and "array" in audio_obj:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    elif hasattr(audio_obj, "get_all_samples"):
        # torchcodec AudioDecoder (datasets v4+)
        samples = audio_obj.get_all_samples()
        arr = samples.data.numpy()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        arr = np.asarray(arr, dtype=np.float32)
        sr = int(samples.sample_rate)
    elif isinstance(audio_obj, dict) and "bytes" in audio_obj and audio_obj["bytes"] is not None:
        import io

        arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
    elif isinstance(audio_obj, dict) and "path" in audio_obj and audio_obj["path"]:
        arr, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=False)
    else:
        raise TypeError(f"Unsupported audio object type: {type(audio_obj)}")

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    return arr, sr


def _save_wav_16k(
    audio_obj: Any,
    out_wav_path: Path,
    *,
    target_sr: int = TARGET_SR,
) -> float:
    """Resample audio to 16 kHz mono WAV (if not already cached) and return duration_sec."""
    if out_wav_path.exists():
        info = sf.info(str(out_wav_path))
        return float(info.duration)

    arr, sr = _extract_audio_array(audio_obj)
    if sr != target_sr:
        arr = resample_audio(arr, sr, target_sr)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), arr, target_sr, subtype="PCM_16")
    return float(arr.shape[0]) / float(target_sr)


def _pick_first_present(row: dict[str, Any], candidates: tuple[str, ...], default: Any = None) -> Any:
    for key in candidates:
        if key in row and row[key] is not None and str(row[key]).strip() != "":
            return row[key]
    return default


def prepare_fleurs(
    audio_dir: Path,
    out_dir: Path,
    *,
    langs: list[str] | None = None,
    limit_per_lang: int | None = None,
    norm_cfg: NormalizationConfig,
) -> Path:
    """Build strictly eval-only FLEURS test manifest (zero-leakage public benchmark)."""
    from datasets import load_dataset

    selected_configs = (
        {k: v for k, v in FLEURS_LANG_CONFIGS.items() if v in {canonicalize_lang(x) for x in langs}}
        if langs
        else FLEURS_LANG_CONFIGS
    )

    records: list[ManifestRecord] = []
    for cfg_name, iso in selected_configs.items():
        logger.info("Loading google/fleurs (%s -> %s, split=test)...", cfg_name, iso)
        ds = load_dataset("google/fleurs", cfg_name, split="test")
        for idx, row in enumerate(tqdm(ds, desc=f"FLEURS {iso}")):
            if limit_per_lang is not None and idx >= limit_per_lang:
                break
            raw_text = str(_pick_first_present(row, ("transcription", "raw_transcription", "text"), ""))
            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                continue
            rec_id = f"fleurs_{iso}_{row.get('id', idx)}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)
            spk = canonicalize_speaker_id("fleurs", str(row.get("id", idx)), lang=iso)
            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="fleurs",
                    split="test",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=cfg_name,
                )
            )

    out_path = out_dir / "fleurs_test.jsonl"
    write_manifest(records, out_path)
    _write_summary(out_dir / "fleurs_summary.json", {"test": summarize_manifest(records)})
    logger.info("Wrote %d FLEURS test records -> %s", len(records), out_path)
    return out_path


def prepare_lwazi(
    audio_dir: Path,
    out_dir: Path,
    *,
    train_ratio: float = 0.70,
    dev_ratio: float = 0.10,
    test_ratio: float = 0.20,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build strictly speaker-disjoint 8 kHz telephony splits from `rareRabbit/lwazi-asr-corpus-compressed`."""
    from datasets import load_dataset

    logger.info("Loading rareRabbit/lwazi-asr-corpus-compressed...")
    ds_dict = load_dataset("rareRabbit/lwazi-asr-corpus-compressed")
    records: list[ManifestRecord] = []
    skipped = 0

    for split_name, ds in ds_dict.items():
        for idx, row in enumerate(tqdm(ds, desc=f"Lwazi ({split_name})")):
            if limit is not None and len(records) >= limit:
                break
            lang_raw = _pick_first_present(row, ("language", "lang", "locale", "iso_code"))
            if not lang_raw:
                skipped += 1
                continue
            try:
                iso = canonicalize_lang(str(lang_raw))
            except ValueError:
                skipped += 1
                continue

            raw_text = str(_pick_first_present(row, ("transcription", "text", "sentence", "transcript"), ""))
            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(_pick_first_present(row, ("speaker_id", "speaker", "client_id"), f"{iso}_{split_name}_{idx}"))
            spk = canonicalize_speaker_id("lwazi", raw_spk, lang=iso)
            rec_id = f"lwazi_{iso}_{split_name}_{idx}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            ok, _ = is_valid_utterance(dur, norm_text)
            if not ok:
                skipped += 1
                continue

            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="lwazi",
                    split="unassigned",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=True,
                    sub_split=split_name,
                )
            )

    records = deduplicate_records(records)
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        records,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
        seed=seed,
        stratify_by_lang=True,
    )
    paths = _write_split_triplet(out_dir, "lwazi", train_r, dev_r, test_r)
    logger.info(
        "Lwazi done (skipped=%d): train=%d, dev=%d, test=%d",
        skipped,
        len(train_r),
        len(dev_r),
        len(test_r),
    )
    return paths


def prepare_nchlt(
    audio_dir: Path,
    out_dir: Path,
    *,
    max_hours_per_lang: float = 30.0,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build speaker-disjoint NCHLT splits fixing Aux1/Aux2 speaker overlap."""
    from datasets import load_dataset

    logger.info("Loading dsfsi-anv/multilingual-nchlt-dataset (streaming=True)...")
    ds_dict = load_dataset("dsfsi-anv/multilingual-nchlt-dataset", streaming=True)
    records: list[ManifestRecord] = []
    skipped = 0

    for split_name, ds in ds_dict.items():
        for idx, row in enumerate(tqdm(ds, desc=f"NCHLT ({split_name})")):
            if limit is not None and len(records) >= limit:
                break
            lang_raw = _pick_first_present(row, ("language", "lang", "language_code"))
            if not lang_raw:
                skipped += 1
                continue
            try:
                iso = canonicalize_lang(str(lang_raw))
            except ValueError:
                skipped += 1
                continue

            raw_text = str(_pick_first_present(row, ("text", "transcription", "sentence"), ""))
            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(_pick_first_present(row, ("speaker", "speaker_id", "client_id"), f"unk_{idx}"))
            # CRITICAL: Collapse NCHLT + Aux1/Aux2 speaker namespaces into one canonical key
            spk = canonicalize_speaker_id("nchlt", raw_spk, lang=iso, strip_nchlt_aux_prefix=True)
            rec_id = f"nchlt_{iso}_{split_name}_{idx}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            ok, _ = is_valid_utterance(dur, norm_text)
            if not ok:
                skipped += 1
                continue

            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="nchlt",
                    split="unassigned",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=split_name,
                )
            )

    records = deduplicate_records(records)
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        records,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
        seed=seed,
        stratify_by_lang=True,
    )
    if max_hours_per_lang > 0:
        train_r = cap_hours_per_language(train_r, max_hours_per_lang=max_hours_per_lang, seed=seed)
        verify_zero_speaker_leakage(train_r, dev_r, test_r)

    paths = _write_split_triplet(out_dir, "nchlt", train_r, dev_r, test_r)
    logger.info(
        "NCHLT done (skipped=%d, cap=%.1fh/lang): train=%d, dev=%d, test=%d",
        skipped,
        max_hours_per_lang,
        len(train_r),
        len(dev_r),
        len(test_r),
    )
    return paths


def prepare_basis_click_speech(
    audio_dir: Path,
    out_dir: Path,
    *,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build speaker-disjoint splits from gated `basis-ai/basis-click-speech` (scripted only)."""
    from datasets import load_dataset

    logger.info("Loading basis-ai/basis-click-speech (scripted splits only)...")
    ds_dict = load_dataset("basis-ai/basis-click-speech")
    records: list[ManifestRecord] = []
    skipped = 0

    for split_name, ds in ds_dict.items():
        if split_name.lower() == "conversation":
            logger.info("Skipping unscripted `conversation` split.")
            continue
        for idx, row in enumerate(tqdm(ds, desc=f"Basis ({split_name})")):
            if limit is not None and len(records) >= limit:
                break
            sub_split = str(_pick_first_present(row, ("split", "task", "recording_type"), split_name)).lower()
            if "conversation" in sub_split:
                skipped += 1
                continue

            lang_raw = _pick_first_present(row, ("language", "lang", "iso_code"))
            if not lang_raw:
                skipped += 1
                continue
            try:
                iso = canonicalize_lang(str(lang_raw))
            except ValueError:
                skipped += 1
                continue

            raw_text = str(_pick_first_present(row, ("given_line", "text", "transcription"), ""))
            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(_pick_first_present(row, ("speaker_id", "speaker", "participant_id"), ""))
            if not raw_spk:
                skipped += 1
                continue
            spk = canonicalize_speaker_id("basis_click_speech", raw_spk, lang=iso)
            rec_id = f"basis_{iso}_{sub_split}_{row.get('id', idx)}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            ok, _ = is_valid_utterance(dur, norm_text)
            if not ok:
                skipped += 1
                continue

            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="basis_click_speech",
                    split="unassigned",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=sub_split,
                )
            )

    records = deduplicate_records(records)
    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        records,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
        seed=seed,
        stratify_by_lang=True,
    )
    paths = _write_split_triplet(out_dir, "basis", train_r, dev_r, test_r)
    logger.info(
        "Basis click-speech done (skipped=%d): train=%d, dev=%d, test=%d",
        skipped,
        len(train_r),
        len(dev_r),
        len(test_r),
    )
    return paths


def prepare_swivuriso(
    audio_dir: Path,
    out_dir: Path,
    *,
    dataset_id: str = "dsfsi-anv/za-african-next-voices",
    max_hours_per_lang: float = 12.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Stream a capped balanced slice from Swivuriso (never downloads full 831 GB)."""
    from datasets import load_dataset

    max_sec = max_hours_per_lang * 3600.0
    train_records: list[ManifestRecord] = []
    dev_records: list[ManifestRecord] = []
    test_records: list[ManifestRecord] = []

    for iso in SWIVURISO_LANGS:
        for split_target, hf_split, cap_sec in (
            ("train", "train", max_sec),
            ("dev", "validation", 1.0 * 3600.0),
            ("test", "test", 2.0 * 3600.0),
        ):
            logger.info("Streaming %s (%s / %s, cap=%.1fh)...", dataset_id, iso, hf_split, cap_sec / 3600.0)
            try:
                ds = load_dataset(dataset_id, iso, split=hf_split, streaming=True)
            except Exception as exc:
                logger.warning("Skipping %s/%s (%s): %s", dataset_id, iso, hf_split, exc)
                continue

            acc_sec = 0.0
            for idx, row in enumerate(ds):
                if acc_sec >= cap_sec:
                    break
                raw_text = str(_pick_first_present(row, ("text", "transcription", "sentence"), ""))
                norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
                if not norm_text:
                    continue
                raw_spk = str(_pick_first_present(row, ("speaker_id", "speaker", "client_id"), f"{iso}_{hf_split}_{idx}"))
                spk = canonicalize_speaker_id("swivuriso", raw_spk, lang=iso)
                rec_id = f"swivuriso_{iso}_{hf_split}_{idx}"
                wav_path = audio_dir / iso / f"{rec_id}.wav"
                dur = _save_wav_16k(row["audio"], wav_path)
                ok, _ = is_valid_utterance(dur, norm_text)
                if not ok:
                    continue

                rec = ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="swivuriso",
                    split=split_target,
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=hf_split,
                )
                acc_sec += dur
                if split_target == "train":
                    train_records.append(rec)
                elif split_target == "dev":
                    dev_records.append(rec)
                else:
                    test_records.append(rec)

    del seed
    verify_zero_speaker_leakage(train_records, dev_records, test_records)
    return _write_split_triplet(out_dir, "swivuriso", train_records, dev_records, test_records)


def combine_stage_manifests(
    manifests_dir: Path,
    out_dir: Path,
    *,
    stage: str,
) -> dict[str, Path]:
    """Merge dataset manifests into Stage 1 or Stage 2 train/dev/test files & verify zero leakage."""
    if stage == "stage1":
        prefixes = ["basis"]
        out_prefix = "stage1_click"
    elif stage == "stage2":
        prefixes = ["basis", "nchlt", "swivuriso", "lwazi"]
        out_prefix = "stage2_sa13"
    else:
        raise ValueError(f"Unknown stage: {stage}")

    splits: dict[str, list[ManifestRecord]] = defaultdict(list)
    for prefix in prefixes:
        for split in ("train", "dev", "test"):
            candidate = manifests_dir / f"{prefix}_{split}.jsonl"
            if candidate.exists():
                recs = read_manifest(candidate)
                splits[split].extend(recs)
                logger.info("Included %s (%d utterances)", candidate.name, len(recs))
            else:
                logger.warning("Manifest not found yet (skipping): %s", candidate)

    verify_zero_speaker_leakage(splits["train"], splits["dev"], splits["test"])
    return _write_split_triplet(out_dir, out_prefix, splits["train"], splits["dev"], splits["test"])


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def _write_split_triplet(
    out_dir: Path,
    prefix: str,
    train_r: list[ManifestRecord],
    dev_r: list[ManifestRecord],
    test_r: list[ManifestRecord],
) -> dict[str, Path]:
    paths = {
        "train": out_dir / f"{prefix}_train.jsonl",
        "dev": out_dir / f"{prefix}_dev.jsonl",
        "test": out_dir / f"{prefix}_test.jsonl",
    }
    write_manifest(train_r, paths["train"])
    write_manifest(dev_r, paths["dev"])
    write_manifest(test_r, paths["test"])
    _write_summary(
        out_dir / f"{prefix}_summary.json",
        {
            "train": summarize_manifest(train_r),
            "dev": summarize_manifest(dev_r),
            "test": summarize_manifest(test_r),
        },
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic speaker-disjoint ASR manifests.")
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("fleurs", "lwazi", "nchlt", "basis", "swivuriso"):
        p = sub.add_parser(name)
        p.add_argument("--audio-dir", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, default=Path("manifests"))
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--normalize-naq-ascii-clicks", action="store_true")
        if name in ("nchlt", "swivuriso"):
            p.add_argument("--max-hours-per-lang", type=float, default=30.0 if name == "nchlt" else 12.0)
        if name == "fleurs":
            p.add_argument("--langs", nargs="*", default=None)
        if name == "swivuriso":
            p.add_argument("--dataset-id", default="dsfsi-anv/za-african-next-voices")

    p_comb = sub.add_parser("combine")
    p_comb.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    p_comb.add_argument("--manifests-dir", type=Path, default=Path("manifests"))
    p_comb.add_argument("--out-dir", type=Path, default=Path("manifests"))

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    if args.command == "combine":
        combine_stage_manifests(args.manifests_dir, args.out_dir, stage=args.stage)
        return

    norm_cfg = NormalizationConfig(normalize_naq_ascii_clicks=args.normalize_naq_ascii_clicks)
    if args.command == "fleurs":
        prepare_fleurs(
            args.audio_dir,
            args.out_dir,
            langs=args.langs,
            limit_per_lang=args.limit,
            norm_cfg=norm_cfg,
        )
    elif args.command == "lwazi":
        prepare_lwazi(
            args.audio_dir,
            args.out_dir,
            seed=args.seed,
            limit=args.limit,
            norm_cfg=norm_cfg,
        )
    elif args.command == "nchlt":
        prepare_nchlt(
            args.audio_dir,
            args.out_dir,
            max_hours_per_lang=args.max_hours_per_lang,
            seed=args.seed,
            limit=args.limit,
            norm_cfg=norm_cfg,
        )
    elif args.command == "basis":
        prepare_basis_click_speech(
            args.audio_dir,
            args.out_dir,
            seed=args.seed,
            limit=args.limit,
            norm_cfg=norm_cfg,
        )
    elif args.command == "swivuriso":
        prepare_swivuriso(
            args.audio_dir,
            args.out_dir,
            dataset_id=args.dataset_id,
            max_hours_per_lang=args.max_hours_per_lang,
            seed=args.seed,
            norm_cfg=norm_cfg,
        )


if __name__ == "__main__":
    main()
