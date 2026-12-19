"""Deterministic JSONL manifest builder for all datasets + Stage 1/Stage 2 mergers.

Aligned with verified Hugging Face repository schemas:
- `basis-ai/basis-click-speech`: 13 scripted `<part>-<lang>` configs
  (`emotion-series-{naq,nd,ss,xh,zu}`, `emotion-single-{naq,xh,zu}`, `read-{naq,nd,ss,xh,zu}`),
  `split="train"`, columns `audio` (48 kHz), `given_line`, `speaker_id`.
  Skips unscripted `conversation`, strips `[cue]` tags, filters CPS outliers,
  85/5/10 speaker-disjoint split stratified by language.
- `dsfsi-anv/multilingual-nchlt-dataset`: 10 per-language configs
  (`afr, nbl, nso, sot, ssw, tsn, tso, ven, xho, zul`), splits `train/validation/test`,
  columns `filename`, `speaker`, `text`, `audio`, `language_code`.
  Canonicalizes speaker IDs across NCHLT + Aux1/Aux2 to eliminate speaker overlap.
- `dsfsi-anv/za-african-next-voices-compressed` (Swivuriso): 7 per-language configs
  (`nbl, sot, tsn, tso, ven, xho, zul`), splits `train/dev/dev_test`,
  columns `audio` (48 kHz opus), `transcript`, `recorder_uuid`, `audio_id`, `duration`.
  Streams a capped balanced slice (default 12h/lang) so we never download all 831 GB.
- `rareRabbit/lwazi-asr-corpus-compressed`: `metadata.csv` + `lwazi_asr_corpus_compressed.zip`,
  columns `file_name, Language, Audio, duration, transcription`; speaker ID extracted from
  `Path(Audio).parent.name`; marks `is_telephony=True` and resamples 8 kHz -> 16 kHz.
- `google/fleurs`: direct `hf_hub_download` of `data/{cfg}/test.tsv` + `audio/test.tar.gz`
  (immune to `datasets` v5 loading-script removal); eval-only (`split="test"`).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import tarfile
import zipfile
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

# Verified FLEURS evaluation configs mapped to canonical ISO 639-3
FLEURS_LANG_CONFIGS: dict[str, str] = {
    "af_za": "afr",
    "zu_za": "zul",
    "xh_za": "xho",
    "nso_za": "nso",
    "en_us": "eng",
}

# Verified 10 configs in `dsfsi-anv/multilingual-nchlt-dataset`
NCHLT_LANG_CONFIGS: tuple[str, ...] = (
    "afr",
    "nbl",
    "nso",
    "sot",
    "ssw",
    "tsn",
    "tso",
    "ven",
    "xho",
    "zul",
)

# Verified 7 configs in `dsfsi-anv/za-african-next-voices-compressed`
SWIVURISO_LANGS: tuple[str, ...] = ("nbl", "sot", "tsn", "tso", "ven", "xho", "zul")

# Verified 13 scripted configs in `basis-ai/basis-click-speech`
# (explicitly skips unscripted `conversation`; note `ss` and `nd` have no `emotion-single`)
BASIS_SCRIPTED_CONFIGS: tuple[tuple[str, str, str], ...] = (
    ("emotion-series-naq", "emotion-series", "naq"),
    ("emotion-series-nd", "emotion-series", "nde"),
    ("emotion-series-ss", "emotion-series", "ssw"),
    ("emotion-series-xh", "emotion-series", "xho"),
    ("emotion-series-zu", "emotion-series", "zul"),
    ("emotion-single-naq", "emotion-single", "naq"),
    ("emotion-single-xh", "emotion-single", "xho"),
    ("emotion-single-zu", "emotion-single", "zul"),
    ("read-naq", "read", "naq"),
    ("read-nd", "read", "nde"),
    ("read-ss", "read", "ssw"),
    ("read-xh", "read", "xho"),
    ("read-zu", "read", "zul"),
)


def _extract_audio_array(audio_obj: Any) -> tuple[np.ndarray, int]:
    """Extract 1D float32 waveform and sample rate from HF datasets audio dict/decoder."""
    if isinstance(audio_obj, dict) and "array" in audio_obj:
        arr = np.asarray(audio_obj["array"], dtype=np.float32)
        sr = int(audio_obj["sampling_rate"])
    elif hasattr(audio_obj, "get_all_samples"):
        samples = audio_obj.get_all_samples()
        arr = samples.data.numpy()
        if arr.ndim == 2:
            arr = arr.mean(axis=0)
        arr = np.asarray(arr, dtype=np.float32)
        sr = int(samples.sample_rate)
    elif isinstance(audio_obj, dict) and "bytes" in audio_obj and audio_obj["bytes"] is not None:
        arr, sr = sf.read(io.BytesIO(audio_obj["bytes"]), dtype="float32", always_2d=False)
    elif isinstance(audio_obj, dict) and "path" in audio_obj and audio_obj["path"]:
        arr, sr = sf.read(audio_obj["path"], dtype="float32", always_2d=False)
    else:
        raise TypeError(f"Unsupported audio object type: {type(audio_obj)}")

    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    return arr, sr


def _save_wav_bytes_16k(
    audio_bytes: bytes,
    out_wav_path: Path,
    *,
    target_sr: int = TARGET_SR,
) -> float:
    """Decode audio bytes, resample to 16 kHz mono WAV if needed, and return duration_sec."""
    if out_wav_path.exists():
        return float(sf.info(str(out_wav_path)).duration)

    arr, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1, dtype=np.float32)
    if sr != target_sr:
        arr = resample_audio(arr, sr, target_sr)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav_path), arr, target_sr, subtype="PCM_16")
    return float(arr.shape[0]) / float(target_sr)


def _save_wav_16k(
    audio_obj: Any,
    out_wav_path: Path,
    *,
    target_sr: int = TARGET_SR,
) -> float:
    """Resample HF audio object to 16 kHz mono WAV (cached) and return duration_sec."""
    if out_wav_path.exists():
        return float(sf.info(str(out_wav_path)).duration)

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


def parse_lwazi_speaker_id(audio_rel_path: str, lang: str) -> str:
    """Extract canonical Lwazi speaker ID from `Audio` path (e.g. `.../isindebele_001/file.wav`)."""
    parent_name = Path(audio_rel_path).parent.name
    if not parent_name or parent_name == ".":
        parent_name = Path(audio_rel_path).stem
    return canonicalize_speaker_id("lwazi", parent_name, lang=lang)


def prepare_fleurs(
    audio_dir: Path,
    out_dir: Path,
    *,
    langs: list[str] | None = None,
    limit_per_lang: int | None = None,
    norm_cfg: NormalizationConfig,
) -> Path:
    """Build strictly eval-only FLEURS test manifest directly from Hub TSV + tar.gz."""
    from huggingface_hub import hf_hub_download

    selected_configs = (
        {k: v for k, v in FLEURS_LANG_CONFIGS.items() if v in {canonicalize_lang(x) for x in langs}}
        if langs
        else FLEURS_LANG_CONFIGS
    )

    records: list[ManifestRecord] = []
    for cfg_name, iso in selected_configs.items():
        logger.info("Downloading google/fleurs %s test TSV + audio archive...", cfg_name)
        tsv_path = hf_hub_download("google/fleurs", f"data/{cfg_name}/test.tsv", repo_type="dataset")
        tar_path = hf_hub_download(
            "google/fleurs", f"data/{cfg_name}/audio/test.tar.gz", repo_type="dataset"
        )

        # Parse TSV: id \t file_name \t raw_transcription \t transcription \t ...
        rows_by_file: dict[str, tuple[str, str]] = {}
        with open(tsv_path, encoding="utf-8") as fh:
            for line_idx, line in enumerate(fh):
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                utt_id, fname, raw_txt = parts[0], parts[1], parts[2]
                rows_by_file[Path(fname).name] = (utt_id or str(line_idx), raw_txt)

        added = 0
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tqdm(tf, desc=f"FLEURS {iso}"):
                if not member.isfile():
                    continue
                if limit_per_lang is not None and added >= limit_per_lang:
                    break
                basename = Path(member.name).name
                if basename not in rows_by_file:
                    continue
                utt_id, raw_text = rows_by_file[basename]
                norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
                if not norm_text:
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                rec_id = f"fleurs_{iso}_{utt_id}_{Path(basename).stem}"
                wav_path = audio_dir / iso / f"{rec_id}.wav"
                dur = _save_wav_bytes_16k(extracted.read(), wav_path)
                spk = canonicalize_speaker_id("fleurs", f"{utt_id}_{Path(basename).stem}", lang=iso)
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
                added += 1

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
    """Build speaker-disjoint 8 kHz telephony splits from `rareRabbit/lwazi-asr-corpus-compressed`."""
    from huggingface_hub import hf_hub_download

    logger.info("Downloading rareRabbit/lwazi-asr-corpus-compressed metadata + zip...")
    csv_path = hf_hub_download(
        "rareRabbit/lwazi-asr-corpus-compressed", "metadata.csv", repo_type="dataset"
    )
    zip_path = hf_hub_download(
        "rareRabbit/lwazi-asr-corpus-compressed",
        "lwazi_asr_corpus_compressed.zip",
        repo_type="dataset",
    )

    records: list[ManifestRecord] = []
    skipped = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        # Index zip members by both full path and basename fallback
        zip_names = set(zf.namelist())
        by_suffix: dict[str, str] = {}
        for name in zip_names:
            by_suffix[Path(name).name] = name

        with open(csv_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(tqdm(reader, desc="Lwazi-8k")):
                if limit is not None and len(records) >= limit:
                    break
                lang_raw = row.get("Language", "")
                try:
                    iso = canonicalize_lang(lang_raw)
                except ValueError:
                    skipped += 1
                    continue

                raw_text = str(row.get("transcription", ""))
                norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
                if not norm_text:
                    skipped += 1
                    continue

                audio_rel = str(row.get("Audio", "")).strip()
                member_name = audio_rel if audio_rel in zip_names else by_suffix.get(Path(audio_rel).name)
                if not member_name:
                    skipped += 1
                    continue

                spk = parse_lwazi_speaker_id(audio_rel, iso)
                rec_id = f"lwazi_{iso}_{row.get('file_name', idx)}"
                wav_path = audio_dir / iso / f"{rec_id}.wav"
                dur = _save_wav_bytes_16k(zf.read(member_name), wav_path)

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
                        sub_split=str(row.get("line", "telephony")),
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
    langs: list[str] | None = None,
    max_hours_per_lang: float = 30.0,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build speaker-disjoint NCHLT splits across all 10 per-language configs."""
    from datasets import Audio, load_dataset

    selected = (
        [c for c in NCHLT_LANG_CONFIGS if c in {canonicalize_lang(x) for x in langs}]
        if langs
        else list(NCHLT_LANG_CONFIGS)
    )

    records: list[ManifestRecord] = []
    skipped = 0

    train_stream_cap_sec = (
        max_hours_per_lang * 3600.0 * 1.25 if max_hours_per_lang > 0 else float("inf")
    )

    for iso in selected:
        for split_name in ("train", "validation", "test"):
            logger.info("Streaming dsfsi-anv/multilingual-nchlt-dataset (%s / %s)...", iso, split_name)
            try:
                ds = load_dataset(
                    "dsfsi-anv/multilingual-nchlt-dataset", iso, split=split_name, streaming=True
                ).cast_column("audio", Audio(decode=False))
            except Exception as exc:
                logger.warning("Skipping NCHLT %s/%s: %s", iso, split_name, exc)
                continue

            if split_name == "train" and max_hours_per_lang > 0:
                ds = ds.shuffle(seed=seed, buffer_size=2000)

            split_acc_sec = 0.0
            for idx, row in enumerate(tqdm(ds, desc=f"NCHLT {iso}/{split_name}")):
                if limit is not None and len(records) >= limit:
                    break
                if split_name == "train" and split_acc_sec >= train_stream_cap_sec:
                    break
                raw_text = str(row.get("text", ""))
                norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
                if not norm_text:
                    skipped += 1
                    continue

                raw_spk = str(row.get("speaker") or f"{iso}_unk_{idx}")
                # CRITICAL: Collapse NCHLT + Aux1/Aux2 speaker namespaces into one canonical key
                spk = canonicalize_speaker_id("nchlt", raw_spk, lang=iso, strip_nchlt_aux_prefix=True)
                fname = Path(str(row.get("filename", f"{idx}"))).stem
                rec_id = f"nchlt_{iso}_{split_name}_{fname}_{idx}"
                wav_path = audio_dir / iso / f"{rec_id}.wav"
                dur = _save_wav_16k(row["audio"], wav_path)

                ok, _ = is_valid_utterance(dur, norm_text)
                if not ok:
                    skipped += 1
                    continue

                split_acc_sec += dur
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


def prepare_nchlt_eng(
    audio_dir: Path,
    out_dir: Path,
    *,
    max_hours: float = 30.0,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build speaker-disjoint South African English splits from `danielshaps/nchlt_speech_eng` (CC-BY-3.0)."""
    from datasets import Audio, load_dataset

    repo_id = "danielshaps/nchlt_speech_eng"
    records: list[ManifestRecord] = []
    skipped = 0

    train_stream_cap_sec = max_hours * 3600.0 * 1.25 if max_hours > 0 else float("inf")

    for split_name in ("train", "test"):
        logger.info("Streaming %s (%s)...", repo_id, split_name)
        ds = load_dataset(repo_id, split=split_name, streaming=True).cast_column(
            "audio", Audio(decode=False)
        )
        if split_name == "train" and max_hours > 0:
            ds = ds.shuffle(seed=seed, buffer_size=2000)

        split_acc_sec = 0.0
        for idx, row in enumerate(tqdm(ds, desc=f"NCHLT-eng/{split_name}")):
            if limit is not None and len(records) >= limit:
                break
            if split_name == "train" and split_acc_sec >= train_stream_cap_sec:
                break
            if row.get("typos") is True or row.get("disfluency") is True:
                skipped += 1
                continue
            raw_text = str(row.get("text", ""))
            norm_text = normalize_text(raw_text, lang="eng", config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(row.get("speaker_id") or f"eng_unk_{idx}")
            spk = canonicalize_speaker_id("nchlt", raw_spk, lang="eng", strip_nchlt_aux_prefix=True)
            utt_id = str(row.get("utterance_id", idx))
            rec_id = f"nchlt_eng_{split_name}_{raw_spk}_{utt_id}"
            wav_path = audio_dir / "eng" / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            ok, _ = is_valid_utterance(dur, norm_text)
            if not ok:
                skipped += 1
                continue

            split_acc_sec += dur
            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang="eng",
                    speaker_id=spk,
                    dataset="nchlt_eng",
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
    if max_hours > 0:
        train_r = cap_hours_per_language(train_r, max_hours_per_lang=max_hours, seed=seed)
        verify_zero_speaker_leakage(train_r, dev_r, test_r)

    paths = _write_split_triplet(out_dir, "nchlt_eng", train_r, dev_r, test_r)
    logger.info(
        "NCHLT-eng done (skipped=%d, cap=%.1fh): train=%d, dev=%d, test=%d",
        skipped,
        max_hours,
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
    max_duration_sec: float = 40.0,
    seed: int = 42,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Build speaker-disjoint splits from all 13 scripted `basis-ai/basis-click-speech` configs."""
    from datasets import Audio, load_dataset

    records: list[ManifestRecord] = []
    skipped = 0

    for cfg_name, part, iso in BASIS_SCRIPTED_CONFIGS:
        if limit is not None and len(records) >= limit:
            break
        logger.info("Loading basis-ai/basis-click-speech config=%s (lang=%s)...", cfg_name, iso)
        ds = load_dataset(
            "basis-ai/basis-click-speech", cfg_name, split="train", streaming=True
        ).cast_column("audio", Audio(decode=False))
        for idx, row in enumerate(tqdm(ds, desc=f"Basis {cfg_name}")):
            if limit is not None and len(records) >= limit:
                break

            meta_dur = row.get("duration_s")
            if meta_dur is not None and (float(meta_dur) < 0.5 or float(meta_dur) > max_duration_sec):
                skipped += 1
                continue

            raw_text = str(_pick_first_present(row, ("given_line", "text", "transcription"), ""))
            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(_pick_first_present(row, ("speaker_id", "speaker"), ""))
            if not raw_spk:
                skipped += 1
                continue
            # Keep speaker_id stable across all scripted parts (`read`, `emotion-series`, `emotion-single`)
            spk = canonicalize_speaker_id("basis_click_speech", raw_spk)
            rec_id = f"basis_{cfg_name}_{row.get('recording_id', row.get('id', idx))}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            ok, _ = is_valid_utterance(dur, norm_text, max_duration_sec=max_duration_sec)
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
                    sub_split=part,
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
    dataset_id: str = "dsfsi-anv/za-african-next-voices-compressed",
    max_hours_per_lang: float = 12.0,
    seed: int = 42,
    norm_cfg: NormalizationConfig,
) -> dict[str, Path]:
    """Stream a capped balanced slice from Swivuriso (`train`, `dev`, `dev_test`)."""
    from datasets import Audio, load_dataset

    max_sec = max_hours_per_lang * 3600.0
    train_records: list[ManifestRecord] = []
    dev_records: list[ManifestRecord] = []
    test_records: list[ManifestRecord] = []

    for iso in SWIVURISO_LANGS:
        # Verified splits in `za-african-next-voices-compressed`: `train`, `dev`, `dev_test`
        for split_target, hf_split, cap_sec in (
            ("train", "train", max_sec),
            ("dev", "dev", 1.0 * 3600.0),
            ("test", "dev_test", 2.0 * 3600.0),
        ):
            logger.info(
                "Streaming %s (%s / %s, cap=%.1fh)...", dataset_id, iso, hf_split, cap_sec / 3600.0
            )
            try:
                ds = load_dataset(
                    dataset_id, iso, split=hf_split, streaming=True
                ).cast_column("audio", Audio(decode=False))
            except Exception as exc:
                logger.warning("Skipping %s/%s (%s): %s", dataset_id, iso, hf_split, exc)
                continue

            acc_sec = 0.0
            for idx, row in enumerate(ds):
                if acc_sec >= cap_sec:
                    break
                raw_text = str(
                    _pick_first_present(row, ("transcript", "text", "transcription"), "")
                )
                norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
                if not norm_text:
                    continue
                raw_spk = str(
                    _pick_first_present(
                        row,
                        ("recorder_uuid", "speaker_id", "speaker"),
                        f"{iso}_{hf_split}_{idx}",
                    )
                )
                spk = canonicalize_speaker_id("swivuriso", raw_spk, lang=iso)
                audio_id = str(row.get("audio_id", idx))
                rec_id = f"swivuriso_{iso}_{hf_split}_{audio_id}"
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


def prepare_odyssey(
    audio_dir: Path,
    out_dir: Path,
    *,
    limit: int | None = None,
    norm_cfg: NormalizationConfig,
) -> Path:
    """Build strictly eval-only SA code-switching manifest from Odyssey v0.1."""
    from datasets import load_dataset

    repo_id = "ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1"
    logger.info("Loading %s (eval-only)...", repo_id)
    ds_dict = load_dataset(repo_id)

    records: list[ManifestRecord] = []
    skipped = 0
    for split_name, ds in ds_dict.items():
        for idx, row in enumerate(tqdm(ds, desc=f"Odyssey ({split_name})")):
            if limit is not None and len(records) >= limit:
                break
            raw_text = str(
                _pick_first_present(row, ("transcript", "transcription", "text", "sentence"), "")
            )
            lang_field = str(
                _pick_first_present(row, ("language", "primary_language", "lang", "languages"), "eng")
            )
            primary_lang = lang_field.replace("/", ",").replace("+", ",").split(",")[0].strip()
            try:
                iso = canonicalize_lang(primary_lang)
            except ValueError:
                iso = "eng"

            norm_text = normalize_text(raw_text, lang=iso, config=norm_cfg)
            if not norm_text:
                skipped += 1
                continue

            raw_spk = str(
                _pick_first_present(row, ("speaker_id", "speaker", "id"), f"{split_name}_{idx}")
            )
            spk = canonicalize_speaker_id("odyssey", raw_spk)
            rec_id = f"odyssey_{split_name}_{row.get('id', idx)}"
            wav_path = audio_dir / iso / f"{rec_id}.wav"
            dur = _save_wav_16k(row["audio"], wav_path)

            records.append(
                ManifestRecord(
                    id=rec_id,
                    audio_path=str(wav_path),
                    text=norm_text,
                    raw_text=raw_text,
                    lang=iso,
                    speaker_id=spk,
                    dataset="odyssey",
                    split="test",
                    duration_sec=round(dur, 4),
                    sample_rate=TARGET_SR,
                    is_telephony=False,
                    sub_split=lang_field,
                )
            )

    out_path = out_dir / "odyssey_test.jsonl"
    write_manifest(records, out_path)
    _write_summary(out_dir / "odyssey_summary.json", {"test": summarize_manifest(records)})
    logger.info("Wrote %d Odyssey eval records (skipped=%d) -> %s", len(records), skipped, out_path)
    return out_path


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
        prefixes = ["basis", "nchlt", "nchlt_eng", "swivuriso", "lwazi"]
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

    for name in ("fleurs", "lwazi", "nchlt", "nchlt-eng", "basis", "swivuriso", "odyssey"):
        p = sub.add_parser(name)
        p.add_argument("--audio-dir", type=Path, required=True)
        p.add_argument("--out-dir", type=Path, default=Path("manifests"))
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--normalize-naq-ascii-clicks", action="store_true")
        if name in ("nchlt", "nchlt-eng", "swivuriso"):
            p.add_argument(
                "--max-hours-per-lang", type=float, default=12.0 if name == "swivuriso" else 30.0
            )
        if name in ("fleurs", "nchlt"):
            p.add_argument("--langs", nargs="*", default=None)
        if name == "swivuriso":
            p.add_argument(
                "--dataset-id", default="dsfsi-anv/za-african-next-voices-compressed"
            )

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
            langs=args.langs,
            max_hours_per_lang=args.max_hours_per_lang,
            seed=args.seed,
            limit=args.limit,
            norm_cfg=norm_cfg,
        )
    elif args.command == "nchlt-eng":
        prepare_nchlt_eng(
            args.audio_dir,
            args.out_dir,
            max_hours=args.max_hours_per_lang,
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
    elif args.command == "odyssey":
        prepare_odyssey(
            args.audio_dir,
            args.out_dir,
            limit=args.limit,
            norm_cfg=norm_cfg,
        )


if __name__ == "__main__":
    main()
