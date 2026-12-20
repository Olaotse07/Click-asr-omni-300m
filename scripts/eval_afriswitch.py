"""Evaluate click-asr-omni-300m ONNX on intronhealth/AfriSwitch (SA code-switching).

Targets the three South African languages in AfriSwitch (each switching natively
with English): ``afrikaans`` (``afr``), ``tswana`` (``tsn``), and ``zulu`` (``zul``).
Requires approved access to the gated ``intronhealth/AfriSwitch`` dataset.

Compares greedy vs. optional CTC prefix beam search + SA n-gram LM + ITN on the
exact same ONNX forward pass.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

from click_asr.data.augment import resample_audio
from click_asr.data.normalize import NormalizationConfig, normalize_text
from click_asr.eval.beam_decode import ctc_prefix_beam_decode, load_ngram_lm
from click_asr.eval.evaluate import ONNXCTCPredictor
from click_asr.eval.itn import apply_itn
from click_asr.eval.metrics import evaluate_predictions

AFRISWITCH_SA_SHARDS: dict[str, tuple[str, list[str]]] = {
    "afr": ("afrikaans", ["data/afrikaans/test-00000-of-00001.parquet"]),
    "tsn": (
        "tswana",
        [
            "data/tswana/test-00000-of-00002.parquet",
            "data/tswana/test-00001-of-00002.parquet",
        ],
    ),
    "zul": (
        "zulu",
        [
            "data/zulu/test-00000-of-00003.parquet",
            "data/zulu/test-00001-of-00003.parquet",
            "data/zulu/test-00002-of-00003.parquet",
        ],
    ),
}

_TEXT_KEYS = ("transcript", "transcription", "text", "sentence", "normalized_text")


def _extract_wav_16k(audio_val: object) -> tuple[object, float]:
    if isinstance(audio_val, dict):
        raw_bytes = audio_val.get("bytes")
        raw_path = audio_val.get("path")
        if raw_bytes is not None:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        elif raw_path:
            wav, sr = sf.read(raw_path, dtype="float32")
        else:
            raise ValueError(f"Unsupported audio dict keys: {list(audio_val.keys())}")
    else:
        raise ValueError(f"Unsupported audio column type: {type(audio_val)}")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != 16000:
        wav = resample_audio(wav, sr, 16000)
    return wav, len(wav) / 16000.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v1.1 ONNX on AfriSwitch SA langs.")
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path("onnx_exports/click-asr-omni-300m-v1.1/model.int8.onnx"),
    )
    parser.add_argument(
        "--tokens",
        type=Path,
        default=Path("onnx_exports/click-asr-omni-300m-v1.1/tokens.txt"),
    )
    parser.add_argument(
        "--lm-path",
        type=Path,
        default=Path("lm/sa_multilingual_3gram.json.gz"),
    )
    parser.add_argument("--langs", nargs="+", default=["afr", "tsn", "zul"])
    parser.add_argument("--max-per-lang", type=int, default=40)
    parser.add_argument("--max-duration-sec", type=float, default=25.0)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--lm-alpha", type=float, default=0.35)
    parser.add_argument("--lm-beta", type=float, default=0.4)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/baselines/click_asr_v1_1_afriswitch.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/baselines/click_asr_v1_1_afriswitch.md"),
    )
    args = parser.parse_args()

    norm_cfg = NormalizationConfig()
    pred = ONNXCTCPredictor(args.onnx, args.tokens, num_threads=4, word_delimiter=None)
    lm = load_ngram_lm(args.lm_path) if args.lm_path and args.lm_path.exists() else None

    refs: list[str] = []
    langs: list[str] = []
    greedy_hyps: list[str] = []
    beam_hyps: list[str] = []
    beam_itn_hyps: list[str] = []
    total_audio = 0.0
    t0 = time.perf_counter()

    for iso in args.langs:
        if iso not in AFRISWITCH_SA_SHARDS:
            raise SystemExit(f"Unsupported AfriSwitch SA lang: {iso}")
        _, shards = AFRISWITCH_SA_SHARDS[iso]
        got = 0
        for rel in shards:
            if got >= args.max_per_lang:
                break
            pq_path = hf_hub_download("intronhealth/AfriSwitch", rel, repo_type="dataset")
            pf = pq.ParquetFile(pq_path)
            cols = pf.schema_arrow.names
            text_col = next((c for c in _TEXT_KEYS if c in cols), None)
            if text_col is None or "audio" not in cols:
                raise SystemExit(f"Unexpected AfriSwitch columns in {rel}: {cols}")
            for rg_idx in range(pf.num_row_groups):
                if got >= args.max_per_lang:
                    break
                tbl = pf.read_row_group(rg_idx, columns=["audio", text_col]).to_pydict()
                for audio_val, raw_txt in zip(tbl["audio"], tbl[text_col], strict=True):
                    if got >= args.max_per_lang:
                        break
                    ref = normalize_text(str(raw_txt or ""), lang=iso, config=norm_cfg)
                    if not ref:
                        continue
                    wav, dur = _extract_wav_16k(audio_val)
                    if dur < 0.5 or dur > args.max_duration_sec:
                        continue
                    logits = pred.infer_logits(wav)
                    g_hyp = pred._ctc_greedy_decode(logits.argmax(axis=-1))
                    if lm is not None:
                        b_hyp = ctc_prefix_beam_decode(
                            logits,
                            pred.id_to_token,
                            blank_id=pred.blank_id,
                            space_token=" ",
                            beam_width=args.beam_width,
                            token_top_k=10,
                            lm=lm,
                            lm_alpha=args.lm_alpha,
                            lm_beta=args.lm_beta,
                        )
                    else:
                        b_hyp = g_hyp
                    refs.append(ref)
                    langs.append(iso)
                    greedy_hyps.append(g_hyp)
                    beam_hyps.append(b_hyp)
                    beam_itn_hyps.append(apply_itn(b_hyp, lang="eng"))
                    total_audio += dur
                    got += 1
                    if got <= 2:
                        print(f"[{iso}] ({dur:.1f}s)\n  REF : {ref}\n  GRDY: {g_hyp}\n  BEAM: {b_hyp}", flush=True)
        print(f"Evaluated {got} AfriSwitch {iso} utterances.", flush=True)

    elapsed = time.perf_counter() - t0
    modes = {
        "greedy": evaluate_predictions(refs, greedy_hyps, langs),
        "beam_lm": evaluate_predictions(refs, beam_hyps, langs),
        "beam_lm_itn": evaluate_predictions(refs, beam_itn_hyps, langs),
    }
    payload = {
        "benchmark": f"intronhealth/AfriSwitch (n={len(refs)})",
        "lm_path": str(args.lm_path) if lm is not None else None,
        "total_audio_sec": round(total_audio, 2),
        "elapsed_sec": round(elapsed, 2),
        "modes": modes,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"## `click-asr-omni-300m v1.1` — AfriSwitch SA Code-Switching (`n={len(refs)}`)",
        "",
        "| Mode | Macro WER (%) | Macro CER (%) | "
        + " | ".join(f"`{c}` WER/CER" for c in args.langs)
        + " |",
        "|---|---:|---:|" + "---:|" * len(args.langs),
    ]
    for mode_name, rep in modes.items():
        m = rep["macro"]
        pl = rep["per_language"]
        cells = [
            f"{pl[c]['wer']*100:.2f}/{pl[c]['cer']*100:.2f}" if c in pl else "—"
            for c in args.langs
        ]
        lines.append(
            f"| `{mode_name}` | **{m['macro_wer']*100:.2f}** | **{m['macro_cer']*100:.2f}** | "
            + " | ".join(cells)
            + " |"
        )
    md = "\n".join(lines) + "\n"
    args.output_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
