"""Apples-to-apples decode-time ablation on held-out FLEURS test clips (CPU INT8 ONNX).

Streams ``n_per_lang`` test utterances per language from ``google/fleurs``, runs a
single ONNX forward pass per clip to collect logits, then compares:
1. Greedy argmax decoding (baseline ``v1.1``).
2. Greedy + lightweight English ITN.
3. Pruned CTC Prefix Beam Search + leak-free Wikipedia SA 3-gram LM.
4. Pruned CTC Prefix Beam Search + SA 3-gram LM + lightweight English ITN.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import time
from pathlib import Path

import requests
import soundfile as sf
from huggingface_hub import get_token, hf_hub_download, hf_hub_url

from click_asr.data.augment import resample_audio
from click_asr.data.normalize import NormalizationConfig, normalize_text
from click_asr.eval.beam_decode import ctc_prefix_beam_decode, load_ngram_lm
from click_asr.eval.evaluate import ONNXCTCPredictor
from click_asr.eval.itn import apply_itn
from click_asr.eval.metrics import evaluate_predictions

FLEURS_CFGS: tuple[tuple[str, str], ...] = (
    ("af_za", "afr"),
    ("en_us", "eng"),
    ("nso_za", "nso"),
    ("xh_za", "xho"),
    ("zu_za", "zul"),
)


def stream_fleurs_clips(
    n_per_lang: int,
    max_duration_sec: float = 16.0,
) -> list[tuple[str, str, object, float]]:
    norm_cfg = NormalizationConfig(normalize_naq_ascii_clicks=True)
    token = get_token()
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    items: list[tuple[str, str, object, float]] = []

    for cfg, lang in FLEURS_CFGS:
        tsv_path = hf_hub_download("google/fleurs", f"data/{cfg}/test.tsv", repo_type="dataset")
        ref_map: dict[str, str] = {}
        with open(tsv_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    ref_map[parts[1]] = parts[2]
        url = hf_hub_url("google/fleurs", f"data/{cfg}/audio/test.tar.gz", repo_type="dataset")
        got = 0
        with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.endswith(".wav"):
                        continue
                    raw_ref = ref_map.get(os.path.basename(member.name))
                    if not raw_ref:
                        continue
                    wav_bytes = tf.extractfile(member).read()
                    wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32")
                    if wav.ndim == 2:
                        wav = wav.mean(axis=1)
                    if sr != 16000:
                        wav = resample_audio(wav, sr, 16000)
                    dur = len(wav) / 16000.0
                    if dur < 1.0 or dur > max_duration_sec:
                        continue
                    ref = normalize_text(raw_ref, lang=lang, config=norm_cfg)
                    if not ref:
                        continue
                    items.append((lang, ref, wav, dur))
                    got += 1
                    if got >= n_per_lang:
                        break
        print(f"  Streamed {got} held-out FLEURS {lang} clips", flush=True)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate greedy vs Beam+LM+ITN on FLEURS.")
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
    parser.add_argument("--n-per-lang", type=int, default=6)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--lm-alpha", type=float, default=0.15)
    parser.add_argument("--lm-beta", type=float, default=2.4)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/baselines/click_asr_v1_1_decode_ablation.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/baselines/click_asr_v1_1_decode_ablation.md"),
    )
    args = parser.parse_args()

    print(f"Streaming {args.n_per_lang} clips/lang from google/fleurs test...", flush=True)
    items = stream_fleurs_clips(args.n_per_lang)

    print(f"Loading ONNX model {args.onnx} and LM {args.lm_path}...", flush=True)
    pred = ONNXCTCPredictor(args.onnx, args.tokens, num_threads=4, word_delimiter=None)
    lm = load_ngram_lm(args.lm_path)
    assert lm is not None

    langs = [x[0] for x in items]
    refs = [x[1] for x in items]

    greedy_hyps: list[str] = []
    greedy_itn_hyps: list[str] = []
    beam_hyps: list[str] = []
    beam_itn_hyps: list[str] = []

    t_beam_total = 0.0
    t_greedy_total = 0.0

    for idx, (lang, ref, wav, dur) in enumerate(items):
        logits = pred.infer_logits(wav)

        tg0 = time.perf_counter()
        g_hyp = pred._ctc_greedy_decode(logits.argmax(axis=-1))
        t_greedy_total += time.perf_counter() - tg0

        tb0 = time.perf_counter()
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
        t_beam_total += time.perf_counter() - tb0

        greedy_hyps.append(g_hyp)
        greedy_itn_hyps.append(apply_itn(g_hyp, lang=lang))
        beam_hyps.append(b_hyp)
        beam_itn_hyps.append(apply_itn(b_hyp, lang=lang))

        if idx % args.n_per_lang == 0:
            print(f"\n[{lang}] ({dur:.1f}s)", flush=True)
            print(f"  REF      : {ref}", flush=True)
            print(f"  GREEDY   : {g_hyp}", flush=True)
            print(f"  BEAM+LM  : {b_hyp}", flush=True)
            if apply_itn(b_hyp, lang=lang) != b_hyp:
                print(f"  BEAM+ITN : {apply_itn(b_hyp, lang=lang)}", flush=True)

    modes = [
        ("greedy", greedy_hyps),
        ("greedy_itn", greedy_itn_hyps),
        ("beam_lm", beam_hyps),
        ("beam_lm_itn", beam_itn_hyps),
    ]
    results: dict[str, dict] = {}
    for name, hyps in modes:
        rep = evaluate_predictions(refs, hyps, langs)
        results[name] = rep

    payload = {
        "benchmark": f"google/fleurs test ({args.n_per_lang} clips/lang, n={len(items)})",
        "lm_path": str(args.lm_path),
        "beam_width": args.beam_width,
        "lm_alpha": args.lm_alpha,
        "lm_beta": args.lm_beta,
        "decode_overhead_ms_per_utt": {
            "greedy": round(1000.0 * t_greedy_total / len(items), 2),
            "beam_lm": round(1000.0 * t_beam_total / len(items), 2),
        },
        "modes": results,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"## `v1.1` Decode-Time Ablation — FLEURS Held-Out (`n={len(items)}`, `{args.n_per_lang}`/lang)",
        "",
        f"LM: `{args.lm_path}` | `beam_width={args.beam_width}`, `alpha={args.lm_alpha}`, `beta={args.lm_beta}`",
        "",
        "| Mode | Macro WER (%) | Macro CER (%) | `afr` WER/CER | `eng` WER/CER | `nso` WER/CER | `xho` WER/CER | `zul` WER/CER | Decode Overhead/utt |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, _ in modes:
        r = results[name]
        m = r["macro"]
        pl = r["per_language"]
        oh = payload["decode_overhead_ms_per_utt"]["beam_lm" if "beam" in name else "greedy"]
        cells = [
            f"{pl[code]['wer']*100:.1f}/{pl[code]['cer']*100:.1f}"
            for code in ("afr", "eng", "nso", "xho", "zul")
        ]
        lines.append(
            f"| `{name}` | **{m['macro_wer']*100:.2f}** | **{m['macro_cer']*100:.2f}** | "
            + " | ".join(cells)
            + f" | `{oh:.1f} ms` |"
        )
    md = "\n".join(lines) + "\n"
    args.output_md.write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    main()
