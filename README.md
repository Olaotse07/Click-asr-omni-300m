# click-asr-omni-300m

- **Hugging Face model & INT8 ONNX:** [`Olaotse07/click-asr-omni-300m`](https://huggingface.co/Olaotse07/click-asr-omni-300m)

Multilingual CTC speech recognition training, evaluation, and CPU-ONNX export pipeline built on [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (Apache-2.0, ~325M parameters).

Covers 13 Southern African languages — the 11 official South African languages plus Khoekhoegowab (`naq`) and Northern/Zimbabwean Ndebele (`nde`) — with speaker-disjoint splits, click-consonant error metrics, 8 kHz telephony augmentation, and INT8 ONNX export for CPU inference.

> **Status:** Complete through Stage 3 (`v1.1`). Zero-shot baselines, Stage 1 click-anchor (`v0.1`), Stage 2 13-language telephony (`v1.0`), Stage 3 full-sentence spacing calibration (`v1.1`), held-out evaluations across 65,312 test utterances, and INT8 ONNX export/parity checks are finished.

---

## Target Languages (13)

| ISO 639-3 | Language | Click Orthography | Data Sources |
|---|---|---|---|
| `zul` | isiZulu | `c`, `q`, `x` clusters | `basis-click-speech`, `NCHLT`, `Swivuriso` (capped), `Lwazi`, `FLEURS` (eval) |
| `xho` | isiXhosa | `c`, `q`, `x` clusters | `basis-click-speech`, `NCHLT`, `Swivuriso` (capped), `Lwazi`, `FLEURS` (eval) |
| `ssw` | siSwati | `c` (and `q`, `x`) clusters | `basis-click-speech`, `NCHLT`, `Lwazi` |
| `nde` | Northern / Zimbabwean Ndebele | `c`, `q`, `x` clusters | `basis-click-speech` |
| `naq` | Khoekhoegowab | `ǀ`, `ǁ`, `ǃ`, `ǂ` × 5 effluxes | `basis-click-speech` |
| `nbl` | isiNdebele (South African) | `c`, `q`, `x` clusters | `NCHLT`, `Swivuriso` (capped), `Lwazi` |
| `afr` | Afrikaans | — | `NCHLT`, `Lwazi`, `FLEURS` (eval) |
| `eng` | South African English | — | `NCHLT-eng`, `FLEURS` (eval), `Odyssey` (eval) |
| `nso` | Sepedi (Northern Sotho) | — | `NCHLT`, `Lwazi`, `FLEURS` (eval) |
| `sot` | Sesotho (Southern Sotho) | `q` clusters | `NCHLT`, `Swivuriso` (capped), `Lwazi` |
| `tsn` | Setswana | — | `NCHLT`, `Swivuriso` (capped), `Lwazi` |
| `tso` | Xitsonga | — | `NCHLT`, `Swivuriso` (capped), `Lwazi` |
| `ven` | Tshivenda | — | `NCHLT`, `Swivuriso` (capped), `Lwazi` |

South African isiNdebele (`nbl`) and Zimbabwean Northern Ndebele (`nde`) are tracked as separate language codes throughout manifests, training, and evaluation.

---

## Base Model & Vocabulary

- **Base checkpoint:** [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (`OmniASRForCTC`, `transformers >= 5.21`, Apache-2.0)
- **Audio input:** 16 kHz mono PCM float32, shape `(batch, 1, num_samples)`, per-sample zero-mean/unit-variance normalized (`eps = 1e-5`)
- **Tokenizer:** `ParakeetTokenizer` (`vocab_size = 10,288`, `blank_token_id = 0`, `pad_token_id = 1`, literal space `' '` at ID `4`)
- **Vocabulary audit:** Verified via `scripts/inspect_model_vocab.py` ([`results/baselines/vocab_audit_omniasr_300m_v2.json`](results/baselines/vocab_audit_omniasr_300m_v2.json)) — zero `<unk>` tokens across all 13 target orthographies, including Khoekhoegowab Unicode clicks (`ǀ`, `ǁ`, `ǂ`, `ǃ`) and Tshivenda/Sepedi/Afrikaans diacritics (`ḓ`, `ḽ`, `ṋ`, `ṱ`, `ṅ`, `š`, `ê`, `ë`, `ï`, `ô`, `ö`, `ü`, `'n`). No CTC head resizing is required.
- **Deployment target:** FP32 and dynamically quantized INT8 ONNX (`onnxruntime` / `sherpa-onnx` / `fast-omniasr`, eager attention export).

---

## Datasets & Data Hygiene

| Dataset | Access | License | Role |
|---|---|---|---|
| [`basis-ai/basis-click-speech`](https://huggingface.co/datasets/basis-ai/basis-click-speech) | Gated (manual review) | `basis-data-license-1.0` | Stage 1 + Stage 2 (`zul`, `xho`, `ssw`, `nde`, `naq`; scripted splits only) |
| [`dsfsi-anv/multilingual-nchlt-dataset`](https://huggingface.co/datasets/dsfsi-anv/multilingual-nchlt-dataset) | Open | SADiLaR / Research | Stage 2 10-language SA backbone (`afr`–`zul`, capped hours per language) |
| [`danielshaps/nchlt_speech_eng`](https://huggingface.co/datasets/danielshaps/nchlt_speech_eng) | Open | `CC-BY-3.0` | Stage 2 South African English (`eng`) train + speaker-disjoint dev/test |
| [`dsfsi-anv/za-african-next-voices-compressed`](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices-compressed) | Gated (click-through) | `CC-BY-4.0` (ASR only; no TTS) | Stage 2 streamed balanced subset (10–15h per language, 7 SA langs) |
| [`rareRabbit/lwazi-asr-corpus-compressed`](https://huggingface.co/datasets/rareRabbit/lwazi-asr-corpus-compressed) | Open | Open research | Stage 2 8 kHz telephony train + held-out `Lwazi-8k` test set |
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | Open | `CC-BY-4.0` | Eval only (`af_za`, `zu_za`, `xh_za`, `nso_za`, `en_us`) |
| [`ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`](https://huggingface.co/datasets/ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1) | Gated (click-through) | `CC-BY-4.0` | Eval only (held-out SA code-switching) |

Preprocessing and split rules enforced in `src/click_asr/data/`:
- **Text normalization (`normalize.py`):** Unicode NFC composition; strips bracketed non-speech tags (e.g. `[sigh]`, `[tongue click]`) and angle tags; preserves SA diacritics, Afrikaans `'n`, and Khoekhoegowab Unicode click letters (`ǀ`, `ǁ`, `ǂ`, `ǃ`); optionally maps ASCII Khoekhoe fallbacks (`||`, `|`, `≠`, word-onset `!`) to Unicode; filters utterances outside `0.5s–20.0s` or extreme character-per-second outliers.
- **Speaker-disjoint splits (`splits.py`):** Canonicalizes NCHLT / Aux1 / Aux2 speaker IDs into a shared namespace to prevent documented speaker overlap across NCHLT subsets; allocates speakers by duration within language strata; enforces `verify_zero_speaker_leakage()` across train/dev/test.
- **Telephony augmentation (`augment.py`):** On-the-fly 8 kHz narrowband resampling (`16k -> 8k -> 16k`), 300–3400 Hz Butterworth bandpass filter, G.711 μ-law (`mu = 255`) 8-bit companding, and additive noise (`10–25 dB` SNR). Skipped for utterances already marked `is_telephony=True`.

---

## Training Configuration

Configs are model-size agnostic (swap `model.model_id` in YAML to target `omniasr-ctc-1b-v2` if needed):

- **Stage 1 (`configs/stage1_click_anchor.yaml`):** Fine-tunes `hf-audio/omniasr-ctc-300m-v2` on scripted `basis-click-speech` (`zul`, `xho`, `ssw`, `nde`, `naq`; `93.7h`, `max_duration_sec=40.0`), frozen 7-layer CNN frontend (`subsampling.conv_layers`), `bf16`, gradient checkpointing, `ctc_zero_infinity=True`, `lr = 4e-5`, cosine decay with 10% warmup, `alpha = 0.5` language balancing (`4` epochs / `3,564` steps).
- **Stage 2 (`configs/stage2_sa13_telephony.yaml`):** Continues from Stage 1 across all 13 languages (`374,184` utterances / ~`515h`: `basis-click-speech` + capped `NCHLT` + streamed `Swivuriso` + `37,345` real 8 kHz `Lwazi` clips), `alpha = 0.5` temperature sampling (`WeightedRandomSampler`), 20% on-the-fly 8 kHz telephony augmentation, `lr = 3e-5` (`2.5` epochs / `29,235` steps), best checkpoint selected on `macro_cer`.
- **Stage 3 / `v1.1` (`configs/stage3_v1.1_spacing_calibration.yaml`):** Continues from `v1.0` for `1,800` steps (`lr = 1.5e-5`, `106.47h` / `47,191` utterances, zero `FLEURS` data) adding full-sentence Afrikaans (`voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans`, `3.25h`, `space% = 16.22%`) and English (`openslr/librispeech_asr` `clean`/`train.100`, `10h`, `space% = 17.74%`) plus balanced 13-language replay (all Basis `naq`/`nde`, `5h` each Basis `ssw`/`xho`/`zul`, `4h` each Swivuriso, `2.5h` each Lwazi, `5h` longer NCHLT `nso`, `1.2h` longer NCHLT `eng`).

---

## Results

### Macro Benchmarks (`65,312` speaker-disjoint test utterances)

| Benchmark | Zero-Shot (`omniasr-300m-v2`) | Stage 2 `v1.0` | Stage 3 **`v1.1`** |
|---|---|---|---|
| **Basis Click Speech** (`n=3,482`, 5 langs) | `57.31%` WER / `16.89%` CER / `39.79%` Click | `33.87%` / `7.10%` / `17.22%` | **`33.51%` / `7.08%` / `16.77%`** |
| **Lwazi-8k Telephony** (`n=10,647`, 9 langs) | `65.29%` WER / `23.99%` CER / `61.83%` Click | `33.47%` / `7.61%` / `25.61%` | **`32.95%` / `7.48%` / `25.60%`** |
| **FLEURS** (`n=3,596`, 5 langs, eval-only) | `33.24%` WER / `8.25%` CER / `28.61%` Click | `55.64%` / `14.61%` / `32.98%` | **`40.17%` / `11.02%` / `32.94%`** |
| **NCHLT** (`n=42,198`, 10 SA langs) | `53.74%` WER / `11.99%` CER / `48.77%` Click | `17.78%` / `3.27%` / `21.86%` | `21.25%` / `3.63%` / `23.87%` |
| **NCHLT English** (`n=5,607`, `eng`) | `40.97%` WER / `11.40%` CER | `14.24%` / `3.03%` | `17.54%` / `3.66%` |

*(Stage 1 `v0.1` Basis Click Speech only: `35.72%` WER / `7.49%` CER / `18.14%` Click-Cluster CER. Full per-language JSON/Markdown outputs live under [`results/baselines/`](results/baselines/).)*

### Click-Consonant Breakdown (`v1.1`, Basis Click Speech & Lwazi-8k)

| Corpus / Language | Utterances | WER (%) | CER (%) | Click-Cluster CER (%) | Click-Place CER (%) | Click Recall (%) | Ref Clicks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basis `naq` (Khoekhoegowab) | 515 | 40.26 | 11.43 | 17.95 | 6.89 | 84.53 | 2,379 |
| Basis `nde` (N. Ndebele) | 287 | 24.26 | 4.39 | 16.29 | 11.74 | 87.88 | 528 |
| Basis `ssw` (siSwati) | 365 | 32.63 | 5.74 | 16.00 | 4.33 | 87.33 | 300 |
| Basis `xho` (isiXhosa) | 1,166 | 31.93 | 6.01 | 13.99 | 7.08 | 88.20 | 1,737 |
| Basis `zul` (isiZulu) | 1,149 | 38.49 | 7.82 | 19.62 | 14.05 | 84.23 | 989 |
| Lwazi-8k `nbl` (SA isiNdebele) | 1,189 | 31.73 | 6.00 | 35.64 | 29.46 | 69.80 | 404 |
| Lwazi-8k `sot` (Sesotho) | 1,190 | 32.36 | 8.94 | 31.15 | 23.77 | 79.51 | 122 |
| Lwazi-8k `ssw` (siSwati) | 1,143 | 32.49 | 6.08 | 19.17 | 10.66 | 83.62 | 647 |
| Lwazi-8k `xho` (isiXhosa) | 1,231 | 30.92 | 5.63 | 13.96 | 6.77 | 87.50 | 960 |
| Lwazi-8k `zul` (isiZulu) | 1,136 | 41.85 | 10.00 | 28.07 | 19.20 | 75.63 | 677 |

*(Zero-shot `naq` reference: `47.64%` CER, `100.00%` Click-Place CER, `0.00%` click recall on `2,379` clicks.)*

### FLEURS Full-Sentence Spacing Recovery (`v1.0` → `v1.1`)

| Language | `v1.0` WER → `v1.1` WER | `v1.0` CER → `v1.1` CER | Δ WER |
|---|---:|---:|---:|
| `afr` | `92.70%` → **`38.72%`** | `24.08%` → **`12.26%`** | `-53.98 pts` |
| `eng` | `51.79%` → **`33.49%`** | `18.71%` → **`13.10%`** | `-18.30 pts` |
| `nso` | `45.01%` → **`40.53%`** | `11.48%` → **`10.74%`** | `-4.48 pts` |
| `xho` | `49.66%` → **`49.39%`** | `10.78%` → `10.88%` | `-0.27 pts` |
| `zul` | `39.02%` → **`38.70%`** | `7.99%` → `8.12%` | `-0.32 pts` |

### CPU ONNX Export & Numerical Parity (`v1.1`, 4 threads, x86_64 Linux)

| Artifact | Size | Peak RSS | 5s Latency p50 / p95 (RTF) | 15s Latency p50 / p95 (RTF) |
|---|---:|---:|---:|---:|
| `model.onnx` (FP32 + `.data`) | `1,243.77 MB` | `2,025.54 MB` | `203.2 / 204.0 ms` (`0.0406`) | `740.9 / 742.2 ms` (`0.0494`) |
| `model.int8.onnx` (QUInt8) | **`312.18 MB`** | **`1,256.21 MB`** | **`147.9 / 148.1 ms` (`0.0296`)** | **`612.2 / 613.8 ms` (`0.0408`)** |

- **Frame-level verification:** `frame_argmax_agreement = 1.0` for both FP32 (`max_abs_diff = 5.1e-5`) and INT8 (`max_abs_diff = 3.08`).
- **300-utt stratified Basis parity (`parity_*_basis300_v1_1.{json,md}`):** PyTorch BF16 `29.76%` WER / `6.22%` CER / `17.54%` Click-Cluster vs. INT8 ONNX `31.05%` WER / `6.64%` CER (`+0.42%`) / `18.55%` Click-Cluster.

### Known Findings & Failure Modes

- **NCHLT short-utterance spacing bias:** In `v1.0`, 100% of `afr` and `eng` training rows came from NCHLT (`0` out of `35,436` `afr` utterances had ≥ 5 words; `space% = 7.8%` for `afr`, `9.0%` for `eng`), causing word fusion on natural full sentences in FLEURS. Stage 3 (`v1.1`) fixed FLEURS `afr`/`eng` (`-53.98` / `-18.30` WER pts) while introducing the inverse trade-off on short NCHLT `afr` fragments (`17.36% → 47.06%` WER, CER `5.02%`; the other 9 NCHLT languages stayed within `-0.01%` to `+0.22%` CER).
- **FLEURS English numerals:** Sample inspection shows the model outputs spelled-out numbers (`twenty five to thirty`) against digit references (`25 to 30`), inflating WER relative to acoustic accuracy.
- **Basis `read-naq` duration distribution:** `69%` of `read-naq` passages exceed `20s` (`p50 = 25.5s`, `p90 = 45.6s`); training configs set `max_duration_sec = 40.0` to retain read speech.
- **Small-sample click variance on `dev_fast`:** `sot` contained only `4` reference `q` clicks in `stage2_sa13_dev_fast.jsonl`, making unweighted macro Click-CER noisy for checkpoint selection. Best checkpoints were selected using `macro_cer`.

---

## Evaluation Metrics

`src/click_asr/eval/metrics.py` reports:
1. **Per-language and macro WER / CER** across all 13 languages.
2. **Click-Consonant CER:**
   - **Click-Cluster CER:** Edit distance over full click orthographic clusters (Nguni `ngc`, `ch`, `gc`, `qh`, `xh`, etc.; Sesotho `q` clusters; Khoekhoegowab 4 influxes × 5 effluxes).
   - **Click-Place CER:** Edit distance over primary click place (`c`/`q`/`x` or `ǀ`/`ǁ`/`ǃ`/`ǂ`), separating missed clicks from aspiration/voicing errors.
   - **Click Recall, Precision, and top confusion pairs.**
3. **8 kHz Telephony subset (`Lwazi-8k`):** Clean 16 kHz vs. 8 kHz telephone channel breakdown.
4. **CPU ONNX telemetry (`bench_cpu.py`):** Disk size (MB), p50/p95 latency and RTF on 5s and 15s clips, and peak process RSS (MB).

Baselines planned on identical speaker-disjoint splits:
- `hf-audio/omniasr-ctc-300m-v2` (zero-shot)
- `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo` (7 SA languages)
- `uctnlp/omniASR-CTC-300M-v2-Zulu-All` (isiZulu)

---

## Quickstart

Requires Python `3.11` or `3.12` and [`uv`](https://docs.astral.sh/uv/). Full `OmniASRForCTC` PyTorch training/inference requires `torch >= 2.6` (Linux CUDA or Apple Silicon).

```bash
# Install dependencies
uv sync --extra dev

# Run unit tests and linter
uv run pytest -v
uv run ruff check src tests scripts

# Inspect base model architecture and 13-language vocabulary coverage
uv run python scripts/inspect_model_vocab.py

# Run 2-step local CPU smoke test (auto-uses proxy mode on Intel macOS where torch < 2.6)
uv run python scripts/smoke_test_cpu.py
```

### Manifest Preparation

```bash
uv run python scripts/prepare_manifests.py fleurs --audio-dir data/audio/fleurs --out-dir manifests
uv run python scripts/prepare_manifests.py lwazi --audio-dir data/audio/lwazi --out-dir manifests
uv run python scripts/prepare_manifests.py nchlt --audio-dir data/audio/nchlt --out-dir manifests --max-hours-per-lang 30
uv run python scripts/prepare_manifests.py nchlt-eng --audio-dir data/audio/nchlt_eng --out-dir manifests --max-hours-per-lang 30
uv run python scripts/prepare_manifests.py basis --audio-dir data/audio/basis --out-dir manifests --normalize-naq-ascii-clicks
uv run python scripts/prepare_manifests.py swivuriso --audio-dir data/audio/swivuriso --out-dir manifests --dataset-id dsfsi-anv/za-african-next-voices-compressed --max-hours-per-lang 12

# Merge and verify zero speaker leakage
uv run python scripts/prepare_manifests.py combine --stage stage1 --manifests-dir manifests --out-dir manifests
uv run python scripts/prepare_manifests.py combine --stage stage2 --manifests-dir manifests --out-dir manifests
```

### Training, Evaluation & ONNX Export

```bash
# GPU pod bootstrap (Linux/CUDA)
export HF_TOKEN="hf_..."
bash scripts/lium_setup.sh

# Train Stage 1 / Stage 2
uv run python -m click_asr.train.train_ctc --config configs/stage1_click_anchor.yaml
uv run python -m click_asr.train.train_ctc --config configs/stage2_sa13_telephony.yaml

# Evaluate PyTorch CTC, Whisper baseline, or ONNX checkpoint
uv run python -m click_asr.eval.evaluate \
  --manifest manifests/stage2_sa13_test.jsonl \
  --backend ctc \
  --model-id hf-audio/omniasr-ctc-300m-v2 \
  --output-json results/baselines/omniasr_300m_zeroshot.json \
  --output-md results/baselines/omniasr_300m_zeroshot.md

# Export FP32 + INT8 ONNX and benchmark on CPU
uv run python -m click_asr.export.to_onnx \
  --model-id checkpoints/stage2_sa13_telephony_v1.0/best_model \
  --output-dir onnx_exports/click-asr-omni-300m

uv run python -m click_asr.export.bench_cpu \
  --onnx onnx_exports/click-asr-omni-300m/model.onnx onnx_exports/click-asr-omni-300m/model.int8.onnx \
  --threads 4
```

---

## Repository Structure

```text
click-asr-omni-300m/
├── pyproject.toml
├── configs/
│   ├── stage1_click_anchor.yaml
│   ├── stage2_sa13_telephony.yaml
│   └── stage3_v1.1_spacing_calibration.yaml
├── src/click_asr/
│   ├── __init__.py               # 13-language metadata & ISO 639-3 alias mapping
│   ├── data/
│   │   ├── normalize.py          # Unicode NFC, cue stripping, click & CPS checks
│   │   ├── splits.py             # Speaker-disjoint splitting & temperature weights
│   │   └── augment.py            # 8 kHz narrowband + G.711 mu-law + SNR noise
│   ├── eval/
│   │   ├── metrics.py            # WER, CER, Click-Cluster/Place CER, Markdown reports
│   │   └── evaluate.py           # PyTorch CTC, Whisper, and ONNXRuntime runners
│   ├── train/
│   │   └── train_ctc.py          # Resumable HF Trainer with balanced sampling
│   └── export/
│       ├── to_onnx.py            # FP32 + INT8 ONNX export & numerical parity check
│       └── bench_cpu.py          # CPU RTF, p50/p95 latency, and RSS telemetry
├── scripts/
│   ├── inspect_model_vocab.py    # 13-language vocabulary coverage audit
│   ├── prepare_manifests.py      # Dataset download/streaming & manifest builder
│   ├── smoke_test_cpu.py         # 2-step CPU CTC + ONNX smoke test
│   └── lium_setup.sh             # Fresh GPU pod bootstrap
├── tests/                        # Unit tests for normalization, splits, metrics, aug
└── results/baselines/            # Vocab audit & evaluation JSON/Markdown outputs
```

---

## License & Acknowledgments

- **Code and trained model weights:** Apache-2.0.
- **Upstream resources:** Built on Meta's Omnilingual ASR (`hf-audio/omniasr-ctc-300m-v2`) and community speech corpora from Basis AI, DSFSI (University of Pretoria), SADiLaR, CSIR (Lwazi), Google (FLEURS), and Odyssey AI Labs. Raw audio is not redistributed; all dataset license restrictions (including the Swivuriso non-TTS terms) are respected.
