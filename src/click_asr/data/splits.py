"""Strictly speaker-disjoint dataset splitting, manifest I/O, and language balancing.

Critical data-hygiene guarantees enforced here:
1. Zero speaker_id leakage across train / dev / test (including NCHLT Aux1/Aux2
   overlap with original NCHLT test sets).
2. Stratified duration-balanced allocation by language (and optional sub-split).
3. Distinct tracking of `nbl` (SA isiNdebele) vs `nde` (Zimbabwean Ndebele).
4. Deterministic JSONL manifest serialization and temperature-balanced sampling
   weights (`p_i ∝ h_i^alpha`) for Stage 2 multilingual training.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from click_asr import canonicalize_lang


class SpeakerLeakageError(ValueError):
    """Raised when one or more speaker IDs appear in multiple dataset splits."""


@dataclass
class ManifestRecord:
    """Single utterance entry in a deterministic JSONL manifest."""

    id: str
    audio_path: str
    text: str
    raw_text: str
    lang: str  # Canonical ISO 639-3 (e.g. zul, xho, ssw, nde, naq, nbl, ...)
    speaker_id: str
    dataset: str  # e.g. basis_click_speech, nchlt, swivuriso, lwazi, fleurs, odyssey
    split: str  # train | dev | test
    duration_sec: float
    sample_rate: int = 16000
    is_telephony: bool = False
    sub_split: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> ManifestRecord:
        return cls(
            id=str(data["id"]),
            audio_path=str(data["audio_path"]),
            text=str(data["text"]),
            raw_text=str(data.get("raw_text", data["text"])),
            lang=canonicalize_lang(str(data["lang"])),
            speaker_id=str(data["speaker_id"]),
            dataset=str(data["dataset"]),
            split=str(data["split"]),
            duration_sec=float(data["duration_sec"]),
            sample_rate=int(data.get("sample_rate", 16000)),
            is_telephony=bool(data.get("is_telephony", False)),
            sub_split=str(data.get("sub_split", "")),
        )


def write_manifest(records: Iterable[ManifestRecord], path: str | Path) -> int:
    """Write ManifestRecord items to a JSONL file. Returns count written."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    """Read a JSONL manifest into a list of ManifestRecord objects."""
    in_path = Path(path)
    records: list[ManifestRecord] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(ManifestRecord.from_dict(json.loads(line)))
    return records


def canonicalize_speaker_id(
    dataset: str,
    raw_speaker_id: str,
    *,
    lang: str | None = None,
    strip_nchlt_aux_prefix: bool = True,
) -> str:
    """Build a canonical speaker key that collapses known cross-subset aliases.

    For NCHLT (`nchlt`, `nchlt_aux1`, `nchlt_aux2`), Aux1/Aux2 speakers overlap
    with original NCHLT speakers under slightly varying prefixes/dataset tags.
    Normalizing all NCHLT variants into the shared `nchlt:<lang>:<id>` namespace
    guarantees speaker-disjoint splits across base NCHLT and Aux1/Aux2.
    """
    ds = dataset.strip().lower()
    spk = str(raw_speaker_id).strip()
    if not spk:
        raise ValueError(f"Empty speaker_id encountered for dataset={dataset!r}")

    if strip_nchlt_aux_prefix and ds.startswith("nchlt"):
        ds = "nchlt"
        # Strip common prefixes like `aux1_`, `aux2_`, `nchlt_`, `trn_`, `tst_`
        lowered = spk.lower()
        for prefix in ("nchlt_aux1_", "nchlt_aux2_", "aux1_", "aux2_", "nchlt_"):
            if lowered.startswith(prefix):
                spk = spk[len(prefix) :]
                break
        if lang:
            return f"{ds}:{canonicalize_lang(lang)}:{spk}"
        return f"{ds}:{spk}"

    return f"{ds}:{spk}"


def deduplicate_records(
    records: Sequence[ManifestRecord],
    *,
    by_audio_and_text: bool = True,
) -> list[ManifestRecord]:
    """Deterministically remove duplicate utterances while preserving first occurrence.

    Uses `(dataset, speaker_id, audio_path)` or `(speaker_id, lang, normalized_text, round(dur, 2))`
    so duplicated NCHLT/Aux rows do not inflate durations or leak across splits.
    """
    seen: set[str] = set()
    unique: list[ManifestRecord] = []
    for rec in records:
        if by_audio_and_text:
            key_str = f"{rec.speaker_id}|{rec.lang}|{rec.text}|{rec.duration_sec:.2f}"
        else:
            key_str = f"{rec.dataset}|{rec.id}|{rec.audio_path}"
        digest = hashlib.sha1(key_str.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        unique.append(rec)
    return unique


def assign_speaker_disjoint_splits(
    records: Sequence[ManifestRecord],
    *,
    train_ratio: float = 0.85,
    dev_ratio: float = 0.05,
    test_ratio: float = 0.10,
    seed: int = 42,
    stratify_by_lang: bool = True,
) -> tuple[list[ManifestRecord], list[ManifestRecord], list[ManifestRecord]]:
    """Partition records into strictly speaker-disjoint train/dev/test splits.

    Guarantees:
    - Every unique `speaker_id` is assigned to EXACTLY ONE split across the entire input
      (even if a speaker recorded utterances in multiple languages or sub-splits!).
    - Speakers are allocated greedily by descending duration within each stratum so
      actual audio hours match `(train_ratio, dev_ratio, test_ratio)` closely.
    - Every language stratum with >= 3 speakers gets at least 1 speaker in each split
      (when the corresponding ratio > 0).
    """
    total_ratio = train_ratio + dev_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio}+{dev_ratio}+{test_ratio}={total_ratio}"
        )
    if any(r < 0 for r in (train_ratio, dev_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative.")

    if not records:
        return [], [], []

    # Group all utterances by speaker_id first so multi-language or multi-subsplit
    # speakers can NEVER be split across train/dev/test.
    speaker_records: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        speaker_records[rec.speaker_id].append(rec)

    # Determine each speaker's primary stratum (dominant language by duration)
    strata_speakers: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for spk, recs in speaker_records.items():
        total_dur = sum(r.duration_sec for r in recs)
        if stratify_by_lang:
            lang_durs: dict[str, float] = defaultdict(float)
            for r in recs:
                lang_durs[r.lang] += r.duration_sec
            primary_stratum = max(lang_durs.items(), key=lambda kv: (kv[1], kv[0]))[0]
        else:
            primary_stratum = "all"
        strata_speakers[primary_stratum].append((spk, total_dur))

    rng = random.Random(seed)
    target_ratios = {"train": train_ratio, "dev": dev_ratio, "test": test_ratio}
    active_splits = [s for s, r in target_ratios.items() if r > 0]

    speaker_to_split: dict[str, str] = {}

    for stratum in sorted(strata_speakers):
        spk_list = list(strata_speakers[stratum])
        # Deterministic shuffle then stable sort by descending duration so ties break
        # reproducibly without systematic bias.
        rng.shuffle(spk_list)
        spk_list.sort(key=lambda item: item[1], reverse=True)

        stratum_total_dur = sum(d for _, d in spk_list) or 1.0
        target_dur = {s: stratum_total_dur * target_ratios[s] for s in active_splits}
        current_dur = {s: 0.0 for s in active_splits}
        current_cnt = {s: 0 for s in active_splits}

        for spk, dur in spk_list:
            # First ensure non-empty splits if we have enough speakers
            empty_splits = [s for s in active_splits if current_cnt[s] == 0]
            if len(spk_list) >= len(active_splits) and empty_splits:
                # Assign smallest remaining duration speakers to dev/test or highest deficit
                # Prioritize the split with largest relative deficit among empty splits,
                # placing the largest speaker in train first.
                if "train" in empty_splits:
                    chosen = "train"
                else:
                    chosen = max(
                        empty_splits,
                        key=lambda s: (target_dur[s] - current_dur[s]) / max(target_dur[s], 1e-9),
                    )
            else:
                # Greedy allocation: pick split with largest relative remaining duration deficit
                chosen = max(
                    active_splits,
                    key=lambda s: (target_dur[s] - current_dur[s]) / max(target_dur[s], 1e-9),
                )

            speaker_to_split[spk] = chosen
            current_dur[chosen] += dur
            current_cnt[chosen] += 1

    train_out: list[ManifestRecord] = []
    dev_out: list[ManifestRecord] = []
    test_out: list[ManifestRecord] = []

    for rec in records:
        assigned = speaker_to_split[rec.speaker_id]
        updated = ManifestRecord(
            id=rec.id,
            audio_path=rec.audio_path,
            text=rec.text,
            raw_text=rec.raw_text,
            lang=rec.lang,
            speaker_id=rec.speaker_id,
            dataset=rec.dataset,
            split=assigned,
            duration_sec=rec.duration_sec,
            sample_rate=rec.sample_rate,
            is_telephony=rec.is_telephony,
            sub_split=rec.sub_split,
        )
        if assigned == "train":
            train_out.append(updated)
        elif assigned == "dev":
            dev_out.append(updated)
        else:
            test_out.append(updated)

    verify_zero_speaker_leakage(train_out, dev_out, test_out)
    return train_out, dev_out, test_out


def verify_zero_speaker_leakage(
    train_records: Sequence[ManifestRecord],
    dev_records: Sequence[ManifestRecord],
    test_records: Sequence[ManifestRecord],
) -> None:
    """Assert that zero speaker_ids appear in more than one split."""
    train_spks = {r.speaker_id for r in train_records}
    dev_spks = {r.speaker_id for r in dev_records}
    test_spks = {r.speaker_id for r in test_records}

    overlaps = {
        "train∩dev": sorted(train_spks & dev_spks),
        "train∩test": sorted(train_spks & test_spks),
        "dev∩test": sorted(dev_spks & test_spks),
    }
    found = {k: v for k, v in overlaps.items() if v}
    if found:
        details = "; ".join(f"{k}: {len(v)} speakers (e.g. {v[:5]})" for k, v in found.items())
        raise SpeakerLeakageError(f"Speaker leakage detected across splits! {details}")


def cap_hours_per_language(
    records: Sequence[ManifestRecord],
    max_hours_per_lang: float,
    *,
    seed: int = 42,
) -> list[ManifestRecord]:
    """Deterministically cap training duration per language (e.g. 25-40h for NCHLT).

    Preserves speaker diversity by shuffling speakers and sampling round-robin across
    speakers within each language up to `max_hours_per_lang`.
    """
    if max_hours_per_lang <= 0:
        return []

    max_sec = max_hours_per_lang * 3600.0
    rng = random.Random(seed)

    by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        by_lang[rec.lang].append(rec)

    selected: list[ManifestRecord] = []
    for lang in sorted(by_lang):
        by_spk: dict[str, list[ManifestRecord]] = defaultdict(list)
        for rec in by_lang[lang]:
            by_spk[rec.speaker_id].append(rec)

        speakers = sorted(by_spk.keys())
        rng.shuffle(speakers)
        for spk in speakers:
            rng.shuffle(by_spk[spk])

        lang_sec = 0.0
        idx = 0
        # Round-robin across speakers so capped slice retains maximum speaker coverage
        while lang_sec < max_sec:
            progressed = False
            for spk in speakers:
                spk_recs = by_spk[spk]
                if idx < len(spk_recs):
                    rec = spk_recs[idx]
                    if lang_sec + rec.duration_sec <= max_sec or lang_sec == 0.0:
                        selected.append(rec)
                        lang_sec += rec.duration_sec
                    progressed = True
                    if lang_sec >= max_sec:
                        break
            if not progressed:
                break
            idx += 1

    return selected


def temperature_sample_weights(
    lang_hours: dict[str, float],
    *,
    alpha: float = 0.5,
) -> dict[str, float]:
    """Compute multilingual temperature-balanced sampling probabilities `p_i ∝ h_i^alpha`.

    With `alpha = 0.5`, low-resource languages (~12-15h like `nde, ssw, naq`) are
    upsampled relative to high-resource languages (~40-60h like `zul, xho, afr`)
    without overfitting tiny sets.
    """
    if not lang_hours:
        return {}
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")

    raw = {lang: (max(hrs, 0.0) ** alpha) for lang, hrs in lang_hours.items() if hrs > 0}
    total = sum(raw.values())
    if total <= 0:
        raise ValueError("At least one language must have positive hours.")
    return {lang: val / total for lang, val in raw.items()}


def summarize_manifest(records: Sequence[ManifestRecord]) -> dict[str, dict[str, float | int]]:
    """Return per-language utterance count, unique speakers, and total hours."""
    stats: dict[str, dict[str, object]] = {}
    by_lang: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        by_lang[rec.lang].append(rec)

    for lang in sorted(by_lang):
        recs = by_lang[lang]
        stats[lang] = {
            "utterances": len(recs),
            "speakers": len({r.speaker_id for r in recs}),
            "hours": round(sum(r.duration_sec for r in recs) / 3600.0, 3),
            "telephony_utterances": sum(1 for r in recs if r.is_telephony),
        }
    return stats  # type: ignore[return-value]
