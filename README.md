# click-asr-omni-300m

Multilingual CTC speech recognition training, evaluation, and CPU-ONNX export pipeline built on [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (Apache-2.0, ~325M parameters).

Covers 13 Southern African languages — the 11 official South African languages plus Khoekhoegowab (`naq`) and Northern/Zimbabwean Ndebele (`nde`) — with speaker-disjoint splits, click-consonant error metrics, 8 kHz telephony augmentation, and INT8 ONNX export for CPU inference.

> **Status:** Pipeline, tests, vocabulary audit, and training/eval/export scripts are implemented. Training and benchmark results will be populated once gated dataset access and GPU runs complete.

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

- **Stage 1 (`configs/stage1_click_anchor.yaml`):** Fine-tunes `hf-audio/omniasr-ctc-300m-v2` on scripted `basis-click-speech` (`zul`, `xho`, `ssw`, `nde`, `naq`), frozen 7-layer CNN frontend (`subsampling.conv_layers`), `bf16`, gradient checkpointing, `ctc_zero_infinity=True`, `lr = 4e-5`, cosine decay with 10% warmup, `alpha = 0.5` language balancing.
- **Stage 2 (`configs/stage2_sa13_telephony.yaml`):** Continues from Stage 1 across all 13 languages (`basis-click-speech` + capped `NCHLT` + capped `Swivuriso` + `Lwazi` train), `alpha = 0.5` temperature sampling (`WeightedRandomSampler`), 20% on-the-fly 8 kHz telephony augmentation, `lr = 3e-5`, best checkpoint selected on `macro_cer`.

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
│   └── stage2_sa13_telephony.yaml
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
