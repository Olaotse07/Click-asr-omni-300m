"""Unit tests guaranteeing zero speaker_id leakage and clean SA language handling."""

from pathlib import Path

import pytest

from click_asr import TARGET_LANGUAGES, canonicalize_lang
from click_asr.data.splits import (
    ManifestRecord,
    SpeakerLeakageError,
    assign_speaker_disjoint_splits,
    canonicalize_speaker_id,
    cap_hours_per_language,
    deduplicate_records,
    read_manifest,
    temperature_sample_weights,
    verify_zero_speaker_leakage,
    write_manifest,
)


def _make_record(
    idx: int,
    *,
    lang: str = "zul",
    speaker_id: str = "spk_1",
    dataset: str = "basis_click_speech",
    duration_sec: float = 4.0,
    split: str = "unassigned",
) -> ManifestRecord:
    return ManifestRecord(
        id=f"{dataset}_{lang}_{idx}",
        audio_path=f"data/{dataset}/{lang}/{idx}.wav",
        text=f"utterance number {idx}",
        raw_text=f"Utterance number {idx}.",
        lang=lang,
        speaker_id=speaker_id,
        dataset=dataset,
        split=split,
        duration_sec=duration_sec,
    )


def test_nbl_and_nde_remain_strictly_distinct():
    assert len(TARGET_LANGUAGES) == 13
    assert canonicalize_lang("nd") == "nde"
    assert canonicalize_lang("nde") == "nde"
    assert canonicalize_lang("nr") == "nbl"
    assert canonicalize_lang("nbl") == "nbl"
    assert canonicalize_lang("nbl") != canonicalize_lang("nde")


def test_nchlt_aux_speaker_canonicalization_prevents_overlap():
    s_orig = canonicalize_speaker_id("nchlt", "001M", lang="zul")
    s_aux1 = canonicalize_speaker_id("nchlt_aux1", "aux1_001M", lang="zul")
    s_aux2 = canonicalize_speaker_id("nchlt_aux2", "nchlt_aux2_001M", lang="zul")
    assert s_orig == s_aux1 == s_aux2 == "nchlt:zul:001M"


def test_speaker_disjoint_split_guarantees_zero_overlap():
    records: list[ManifestRecord] = []
    idx = 0
    for lang in ("zul", "xho", "ssw", "nde", "naq"):
        for spk_num in range(20):
            spk = f"basis:{lang}_spk_{spk_num:03d}"
            for _ in range(5):
                records.append(
                    _make_record(idx, lang=lang, speaker_id=spk, duration_sec=3.0 + (spk_num % 4))
                )
                idx += 1

    # Add a bilingual speaker who appears in both zul and xho — must still stay in 1 split!
    for lang in ("zul", "xho"):
        for _ in range(4):
            records.append(
                _make_record(idx, lang=lang, speaker_id="basis:bilingual_spk", duration_sec=5.0)
            )
            idx += 1

    train_r, dev_r, test_r = assign_speaker_disjoint_splits(
        records, train_ratio=0.85, dev_ratio=0.05, test_ratio=0.10, seed=42
    )

    assert len(train_r) + len(dev_r) + len(test_r) == len(records)
    verify_zero_speaker_leakage(train_r, dev_r, test_r)

    # Confirm bilingual speaker is in exactly one split
    splits_for_bilingual = {
        r.split for r in (train_r + dev_r + test_r) if r.speaker_id == "basis:bilingual_spk"
    }
    assert len(splits_for_bilingual) == 1


def test_verify_zero_speaker_leakage_raises_on_overlap():
    r1 = _make_record(1, speaker_id="nchlt:zul:spk42", split="train")
    r2 = _make_record(2, speaker_id="nchlt:zul:spk42", split="test")
    with pytest.raises(SpeakerLeakageError):
        verify_zero_speaker_leakage([r1], [], [r2])


def test_deduplicate_and_cap_hours_preserve_speaker_diversity():
    records = [
        _make_record(i, lang="afr", speaker_id=f"nchlt:afr:spk_{i % 5}", duration_sec=600.0)
        for i in range(20)
    ]
    # Inject exact duplicate
    records.append(records[0])
    deduped = deduplicate_records(records)
    assert len(deduped) == 20

    # Cap to 1.0 hour (= 3600s -> 6 utterances of 600s)
    capped = cap_hours_per_language(deduped, max_hours_per_lang=1.0, seed=42)
    total_hrs = sum(r.duration_sec for r in capped) / 3600.0
    assert total_hrs <= 1.0 + 1e-6
    # Round-robin across speakers should cover all 5 speakers
    assert len({r.speaker_id for r in capped}) == 5


def test_temperature_sample_weights_upsample_low_resource_langs():
    hours = {"zul": 60.0, "xho": 50.0, "naq": 15.0, "nde": 12.0}
    w_uniform = temperature_sample_weights(hours, alpha=0.0)
    w_balanced = temperature_sample_weights(hours, alpha=0.5)
    w_prop = temperature_sample_weights(hours, alpha=1.0)

    assert abs(sum(w_balanced.values()) - 1.0) < 1e-9
    assert abs(w_uniform["naq"] - 0.25) < 1e-9
    # With alpha=0.5, low-resource `nde` gets a higher share than linear (alpha=1.0)
    assert w_balanced["nde"] > w_prop["nde"]
    assert w_balanced["zul"] < w_prop["zul"]


def test_manifest_jsonl_roundtrip(tmp_path: Path):
    recs = [
        _make_record(1, lang="naq", speaker_id="basis:naq_01", split="train"),
        _make_record(2, lang="nbl", speaker_id="nchlt:nbl:01", split="test"),
    ]
    out_file = tmp_path / "sample.jsonl"
    written = write_manifest(recs, out_file)
    assert written == 2
    loaded = read_manifest(out_file)
    assert loaded == recs
