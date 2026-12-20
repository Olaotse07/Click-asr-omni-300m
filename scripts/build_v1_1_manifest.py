"""Build v1.1 full-sentence spacing-calibration training manifest.

Combines:
- Full-sentence Afrikaans from `voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans`
  (>= 4 words, cap 12h, zero FLEURS leakage).
- Full-sentence English from `openslr/librispeech_asr` (`clean`, `train.100`,
  >= 5 words, cap 10h, zero FLEURS leakage).
- Balanced 13-language replay from cached `manifests/stage2_sa13_train.jsonl`:
  all Basis naq/nde, 5h each Basis ssw/xho/zul, 4h each Swivuriso 7 langs,
  2.5h each Lwazi 9 langs, 5h longer (>=5 words) NCHLT nso, 2h longer (>=5 words)
  NCHLT afr and nchlt_eng.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

from click_asr.data.augment import resample_audio
from click_asr.data.normalize import NormalizationConfig, is_valid_utterance, normalize_text

TARGET_SR = 16000
SEED = 42


def save_wav(audio_obj: dict | object, out_path: Path) -> tuple[float, int]:
    """Decode HF Audio(decode=False) bytes/path to 16 kHz mono WAV."""
    raw_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
    raw_path = audio_obj.get("path") if isinstance(audio_obj, dict) else None
    if raw_bytes is not None:
        arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
    elif raw_path:
        arr, sr = sf.read(raw_path, dtype="float32")
    else:
        raise ValueError(f"Unsupported audio object keys: {type(audio_obj)}")
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    arr = np.asarray(arr, dtype=np.float32)
    if sr != TARGET_SR:
        arr = resample_audio(arr, sr, TARGET_SR)
        sr = TARGET_SR
    dur = len(arr) / float(sr)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(out_path, arr, sr, subtype="PCM_16")
    return dur, sr


def space_pct(rows: list[dict]) -> float:
    total_chars = sum(len(r["text"]) for r in rows)
    total_spaces = sum(r["text"].count(" ") for r in rows)
    return 100.0 * total_spaces / total_chars if total_chars else 0.0


def main() -> None:
    rng = random.Random(SEED)
    norm_cfg = NormalizationConfig()

    # 1. OpenSLR-32 Afrikaans full sentences
    afr_dir = Path("data/audio/openslr32_afr")
    afr_rows: list[dict] = []
    afr_dur = 0.0
    afr_cap = 12.0 * 3600.0
    print("Streaming voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans...", flush=True)
    ds_afr = load_dataset(
        "voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans",
        split="train",
        streaming=True,
    ).cast_column("audio", Audio(decode=False))

    for idx, ex in enumerate(ds_afr):
        raw_text = str(ex.get("transcription") or "").strip()
        text = normalize_text(raw_text, lang="afr", config=norm_cfg)
        if len(text.split()) < 4:
            continue
        uid = hashlib.md5(f"openslr32_afr:{idx}:{raw_text}".encode()).hexdigest()[:16]
        out_path = afr_dir / f"oslr32_afr_{uid}.wav"
        try:
            if out_path.exists():
                info = sf.info(out_path)
                dur, sr = info.duration, info.samplerate
            else:
                dur, sr = save_wav(ex["audio"], out_path)
        except Exception as e:
            print(f"  [WARN] afr idx={idx}: {e}", flush=True)
            continue
        if dur < 1.0 or dur > 30.0:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
        if not is_valid_utterance(dur, text, max_duration_sec=30.0)[0]:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
        afr_rows.append(
            {
                "id": f"openslr32_afr_{uid}",
                "audio_path": str(out_path),
                "text": text,
                "raw_text": raw_text,
                "lang": "afr",
                "speaker_id": f"openslr32_afr:spk_{idx // 50}",
                "dataset": "openslr32_afr",
                "split": "train",
                "duration_sec": round(dur, 4),
                "sample_rate": sr,
                "is_telephony": False,
            }
        )
        afr_dur += dur
        if len(afr_rows) % 500 == 0:
            print(f"  afr: {len(afr_rows)} utts, {afr_dur/3600:.2f}h", flush=True)
        if afr_dur >= afr_cap:
            break
    print(f"DONE openslr32_afr: {len(afr_rows)} utts, {afr_dur/3600:.2f}h, space%={space_pct(afr_rows):.2f}%", flush=True)

    # 2. LibriSpeech train.100 English full sentences
    eng_dir = Path("data/audio/librispeech_eng")
    eng_rows: list[dict] = []
    eng_dur = 0.0
    eng_cap = 10.0 * 3600.0
    print("Streaming openslr/librispeech_asr (clean, train.100)...", flush=True)
    ds_eng = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="train.100",
        streaming=True,
    ).cast_column("audio", Audio(decode=False))

    for idx, ex in enumerate(ds_eng):
        raw_text = str(ex.get("text") or "").strip()
        text = normalize_text(raw_text, lang="eng", config=norm_cfg)
        if len(text.split()) < 5:
            continue
        lid = str(ex.get("id") or idx)
        spk = str(ex.get("speaker_id") or "unk")
        out_path = eng_dir / f"ls_{lid}.wav"
        try:
            if out_path.exists():
                info = sf.info(out_path)
                dur, sr = info.duration, info.samplerate
            else:
                dur, sr = save_wav(ex["audio"], out_path)
        except Exception as e:
            print(f"  [WARN] eng idx={idx}: {e}", flush=True)
            continue
        if dur < 1.5 or dur > 30.0:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
        if not is_valid_utterance(dur, text, max_duration_sec=30.0)[0]:
            if out_path.exists():
                out_path.unlink(missing_ok=True)
            continue
        eng_rows.append(
            {
                "id": f"librispeech_eng_{lid}",
                "audio_path": str(out_path),
                "text": text,
                "raw_text": raw_text,
                "lang": "eng",
                "speaker_id": f"librispeech:{spk}",
                "dataset": "librispeech_clean",
                "split": "train",
                "duration_sec": round(dur, 4),
                "sample_rate": sr,
                "is_telephony": False,
            }
        )
        eng_dur += dur
        if len(eng_rows) % 500 == 0:
            print(f"  eng: {len(eng_rows)} utts, {eng_dur/3600:.2f}h", flush=True)
        if eng_dur >= eng_cap:
            break
    print(f"DONE librispeech_eng: {len(eng_rows)} utts, {eng_dur/3600:.2f}h, space%={space_pct(eng_rows):.2f}%", flush=True)

    # 3. Replay from cached manifests/stage2_sa13_train.jsonl
    print("Sampling balanced replay from manifests/stage2_sa13_train.jsonl...", flush=True)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with open("manifests/stage2_sa13_train.jsonl") as f:
        for line in f:
            r = json.loads(line)
            buckets[(r["dataset"], r["lang"])].append(r)

    def sample_hours(rows: list[dict], cap_hours: float, min_words: int = 0) -> list[dict]:
        filtered = [r for r in rows if len(r["text"].split()) >= min_words] if min_words > 0 else list(rows)
        rng.shuffle(filtered)
        out: list[dict] = []
        tot = 0.0
        cap = cap_hours * 3600.0
        for r in filtered:
            out.append(r)
            tot += float(r['duration_sec'])
            if tot >= cap:
                break
        return out

    replay_rows: list[dict] = []
    # Basis: ALL naq & nde, 5h each ssw/xho/zul
    replay_rows.extend(buckets[("basis_click_speech", "naq")])
    replay_rows.extend(buckets[("basis_click_speech", "nde")])
    for lang in ("ssw", "xho", "zul"):
        replay_rows.extend(sample_hours(buckets[("basis_click_speech", lang)], 5.0))
    # Swivuriso: 4h each of 7 langs
    for lang in ("nbl", "sot", "tsn", "tso", "ven", "xho", "zul"):
        replay_rows.extend(sample_hours(buckets[("swivuriso", lang)], 4.0))
    # Lwazi: 2.5h each of 9 langs (real 8 kHz telephony!)
    for lang in ("nbl", "nso", "sot", "ssw", "tsn", "tso", "ven", "xho", "zul"):
        replay_rows.extend(sample_hours(buckets[("lwazi", lang)], 2.5))
    # Longer NCHLT replay (>=5 words) for nso (5h), afr (2h), eng (2h)
    nso_long = sample_hours(buckets[("nchlt", "nso")], 5.0, min_words=5)
    afr_long = sample_hours(buckets[("nchlt", "afr")], 2.0, min_words=5)
    eng_long = sample_hours(buckets[("nchlt_eng", "eng")], 2.0, min_words=5)
    print(f"  longer NCHLT nso(>=5w): {len(nso_long)} utts, {sum(r['duration_sec'] for r in nso_long)/3600:.2f}h, space%={space_pct(nso_long):.2f}%")
    print(f"  longer NCHLT afr(>=5w): {len(afr_long)} utts, {sum(r['duration_sec'] for r in afr_long)/3600:.2f}h, space%={space_pct(afr_long):.2f}%")
    print(f"  longer NCHLT eng(>=5w): {len(eng_long)} utts, {sum(r['duration_sec'] for r in eng_long)/3600:.2f}h, space%={space_pct(eng_long):.2f}%")
    replay_rows.extend(nso_long)
    replay_rows.extend(afr_long)
    replay_rows.extend(eng_long)

    all_rows = afr_rows + eng_rows + replay_rows
    rng.shuffle(all_rows)

    out_manifest = Path("manifests/v1_1_calib_train.jsonl")
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\n=== v1_1_calib_train.jsonl SUMMARY ===", flush=True)
    print(f"{'LANG':<6} {'UTTS':>7} {'HOURS':>7} {'TELE':>6} {'WORDS/U':>8} {'SPACE%':>7}")
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_lang[r["lang"]].append(r)
    tot_h = 0.0
    for lang in sorted(by_lang):
        rs = by_lang[lang]
        h = sum(float(r['duration_sec']) for r in rs) / 3600.0
        tot_h += h
        tel = sum(1 for r in rs if r.get("is_telephony"))
        wpu = sum(len(r["text"].split()) for r in rs) / len(rs)
        sp = space_pct(rs)
        print(f"{lang:<6} {len(rs):>7} {h:>7.2f} {tel:>6} {wpu:>8.2f} {sp:>6.2f}%")
    print(f"TOTAL: {len(all_rows)} utts, {tot_h:.2f}h, space%={space_pct(all_rows):.2f}%", flush=True)


if __name__ == "__main__":
    main()
