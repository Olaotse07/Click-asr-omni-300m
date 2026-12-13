# `click-asr-omni-300m`

**First open-source, Apache-2.0, CPU-ONNX multilingual ASR model covering all 11 official South African languages plus Khoekhoegowab (`naq`) and Zimbabwean Ndebele (`nd`) — 13 Southern African languages total — with explicit click-consonant fidelity and 8 kHz telephony robustness.**

> **Status:** Planning & Spec Complete — ready for Phase 0 (local setup) and Lium GPU training (**$12.00 total compute budget**).
> **Note for New Coding Session:** No code has been written yet. Read this spec end-to-end, verify Day-0 prerequisites (Hugging Face token + dataset access), and execute Phase 0 locally before launching any Lium GPU pod.

---

## 1. Why This Model Exists (Verified Open-Source Gap)

As of December 2026, open-source Southern African ASR has four concrete gaps:
1. **Unpublished Click-Speech SOTA:** Basis AI demonstrated in `basis-ai/basis-click-speech` that fine-tuning Meta Omnilingual ASR on just ~6.5h of Khoekhoegowab (`naq`) cut CER to **6.6%** (vs. 42.2% for Gemini 3.1 Pro), Swati (`ss`) to **2.8% CER**, and Ndebele (`nd`) to **3.1% CER** — **but never published the model weights**.
2. **Fragmented Single-Language or Partial SA Checkpoints:**
   - `uctnlp/omniASR-CTC-{300M,1B,3B}-v2-Zulu-All` covers **isiZulu only**.
   - `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo` (0.8B offline Whisper) covers **7 SA languages** (`tsn, zul, xho, sot, tso, nbl, ven`; self-reported 15.01% WER / 5.10% CER) and omits Afrikaans (`afr`), South African English (`eng-ZA`), Sepedi (`nso`), siSwati (`ssw`), Khoekhoegowab (`naq`), and Zimbabwean Ndebele (`nd`).
   - `Modularcomputing/dynamic-asr` fine-tuned `omniASR_CTC_1B_v2` for Nigerian languages (`en-NG, pcm, ig, yo, ha`, mean CER 0.071) — **no South African counterpart exists**.
3. **No 8 kHz Telephony Benchmark or Robustness:** Nearly all 2025–2026 African open ASR checkpoints are trained solely on clean 16–48 kHz microphone audio and degrade severely on real South African 8 kHz call-center telephony (`Lwazi`).
4. **CPU-First Edge Deployment:** Whisper-large-v3-turbo (809M encoder-decoder) is heavy on CPU and prone to hallucination loops on silence. A 325M CTC model (`omniASR-CTC-300M-v2`) exports cleanly to **INT8 ONNX** (`fast-omniasr` / `sherpa-onnx`), runs at real-time-or-faster on standard CPUs without PyTorch/fairseq2, and never hallucinates out-of-audio text.

---

## 2. Target Languages (13 Total)

| # | Language | ISO 639-3 | Click Language? | Primary Free Data Sources |
|---:|---|---|:---:|---|
| 1 | **isiZulu** | `zul` (`zu`) | Yes | `basis-click-speech` (35.04h scripted) + `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 2 | **isiXhosa** | `xho` (`xh`) | Yes | `basis-click-speech` (42.99h scripted) + `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 3 | **siSwati** | `ssw` (`ss`) | Yes | `basis-click-speech` (13.28h scripted) + `NCHLT` + `Lwazi` 8kHz |
| 4 | **Northern / Zimbabwean Ndebele** | `nde` (`nd`) | Yes | `basis-click-speech` (12.90h scripted) |
| 5 | **Khoekhoegowab (Nama/Damara)** | `naq` | Yes (20 click phonemes) | `basis-click-speech` (15.42h scripted) |
| 6 | **isiNdebele (South African)** | `nbl` | Yes | `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 7 | **Afrikaans** | `afr` (`af`) | No | `NCHLT` + `Lwazi` 8kHz + `FLEURS` (eval) |
| 8 | **South African English** | `eng` (`en-ZA`) | No | `NCHLT` + `Lwazi` 8kHz |
| 9 | **Sepedi (Northern Sotho)** | `nso` | No | `NCHLT` + `Lwazi` 8kHz + `FLEURS` (eval) |
| 10 | **Sesotho (Southern Sotho)** | `sot` (`st`) | Yes (`q` clicks) | `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 11 | **Setswana** | `tsn` (`tn`) | No | `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 12 | **Xitsonga** | `tso` (`ts`) | No | `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |
| 13 | **Tshivenda** | `ven` (`ve`) | No | `NCHLT` + `Swivuriso` (subset) + `Lwazi` 8kHz |

> **Important Note on `nbl` vs `nde`:** South African isiNdebele (`nbl`, present in `NCHLT`, `Swivuriso`, `Lwazi`) and Zimbabwean Northern Ndebele (`nde`/`nd`, present in `basis-click-speech`) are distinct varieties with different orthographies and vocabularies. Keep them explicitly tracked as separate language codes in all manifests and evaluation tables!

---

## 3. Base Architecture & Deployment Stack

| Component | Verified Artifact / Reference | Specs & Notes |
|---|---|---|
| **Base Model** | [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (mirror of [`facebook/omniASR-CTC-300M`](https://huggingface.co/facebook/omniASR-CTC-300M) v2 / `facebookresearch/omnilingual-asr`) | **325,494,996 params** (~325M), 1.3 GiB FP32, ~2 GiB inference VRAM, RTF `0.001` on GPU (96x RT), **Apache-2.0**. Natively supported in Hugging Face `transformers` (`docs/transformers/model_doc/omniasr`). |
| **Input Audio Format** | 16 kHz mono PCM float32 | All 48 kHz (`basis-click-speech`, `Swivuriso`) and 8 kHz (`Lwazi`) corpora are resampled cleanly to 16 kHz mono before feature extraction (note: upsampling 8 kHz telephony to 16 kHz preserves its narrowband 4 kHz cutoff, teaching telephony robustness!). |
| **Tokenizer / Vocab** | Check base `omniASR-CTC-300M-v2` SentencePiece / character CTC vocab in Phase 0 | Verify coverage of Khoekhoegowab click graphemes (`ǀ`, `ǁ`, `ǃ`, `ǂ` and/or ASCII/orthographic forms used in `basis-click-speech` `given_line`) and Venda/Sesotho diacritics (`ḓ, ḽ, ṋ, ṱ, ṅ`, etc.) before training so zero target characters map to `<unk>`! |
| **ONNX / CPU Deployment** | [`fast-omniasr`](https://pypi.org/project/fast-omniasr/) (standalone ONNX Runtime / TensorRT, no PyTorch/fairseq2) & `sherpa-onnx` | Reference INT8 export: `csukuangfj2/sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-v2-2026-02-05`. Target export: FP32 + INT8 dynamic-quantized ONNX (~330–400 MB) with verified WER/CER delta <= 0.3% vs PyTorch. |

---

## 4. Free Datasets, Preprocessing Rules & License Hygiene

Every training and evaluation dataset below is **$0**.

| Dataset (Exact HF ID) | Access | License | Role in `click-asr-omni-300m` | Mandatory Preprocessing & Data Hygiene Rules |
|---|---|---|---|---|
| [`basis-ai/basis-click-speech`](https://huggingface.co/datasets/basis-ai/basis-click-speech) | **Manual human-reviewed gate** (request immediately!) | `basis-data-license-1.0` (open/commercial weights OK; no raw audio resale) | **Click Anchor (Stage 1 + Stage 2):** 119.62h scripted (`zu` 35.04h, `xh` 42.99h, `ss` 13.28h, `nd` 12.90h, `naq` 15.42h across `read`, `emotion-series`, `emotion-single`). Skip the 181.1h unscripted `conversation` split (no transcripts). | 1. **Strip bracketed cues** from `given_line` in `emotion-single` (e.g., `[sigh]`, `[scoff]`, `[tongue click]`, `[laugh]`) using regex before normalization.<br>2. **Speaker-disjoint splits:** Join `speaker_id` via `speakers.jsonl` (85% train / 5% dev / 10% test by unique speaker, stratified by language & split).<br>3. Note `given_line` is the instructed prompt (ASR-screened by Basis for major deviations, not 100% human-transcribed): filter extreme audio-duration-to-character-ratio outliers.<br>4. Resample 48 kHz -> 16 kHz mono. |
| [`dsfsi-anv/multilingual-nchlt-dataset`](https://huggingface.co/datasets/dsfsi-anv/multilingual-nchlt-dataset) | **Instant open access** | SADiLaR / Research open (`dsfsi-anv`) | **11-Language SA Backbone (Stage 2):** 1,420+ h, 440,738 rows, **only 53 GB on HF**, covers **all 11 SA official languages** (critical for `afr, eng-ZA, nso, ssw` missing from Swivuriso!). | 1. **CRITICAL Speaker-Overlap Fix:** NCHLT Aux1/Aux2 have documented speaker overlap with original NCHLT test sets. Deduplicate and construct **strictly speaker-disjoint train/dev/test splits** using the `speaker` column!<br>2. Cap per-language hours (e.g., 25–40h/lang balanced sample in Stage 2) so training fits easily within the $12 Lium budget. |
| [`dsfsi-anv/za-african-next-voices`](https://huggingface.co/datasets/dsfsi-anv/za-african-next-voices) (use `-compressed` or `streaming=True`) | Click-through gate | `CC-BY-4.0` + anti-TTS rider (**100% clean for ASR!**) | **Natural Conversational Diversity (Stage 2):** 3,000h across 7 SA langs (`zul, xho, sot, tsn, tso, nbl, ven`). **Do NOT download all 831 GB!** | 1. Stream or download a capped balanced slice (e.g., **10–15h per language = ~70–105h total**) via `-compressed` or `streaming=True` into local 16 kHz WebDataset/Parquet shards.<br>2. Respect the dataset's official speaker-disjoint splits; never leak dev/test speakers. |
| [`rareRabbit/lwazi-asr-corpus-compressed`](https://huggingface.co/datasets/rareRabbit/lwazi-asr-corpus-compressed) | **Instant open access** | Open research corpus | **Real 8 kHz Telephony Train + Eval:** Real South African telephone-channel speech across **all 11 SA official languages**. | 1. Partition strictly by speaker into telephony train + **held-out `Lwazi-8k` test benchmark**.<br>2. Complement with on-the-fly 8 kHz narrowband / G.711 mu-law codec simulation applied to ~20% of clean training utterances in Stage 2! |
| [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | **Instant open access** | `CC-BY-4.0` | **Public Zero-Leakage Eval Only** (`af_za`, `zu_za`, `xh_za`, `nso_za`, `en_us`/`en` sanity). | Strictly evaluation-only. Never train on FLEURS. |
| [`ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`](https://huggingface.co/datasets/ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1) | Click-through gate (139 MB) | `CC-BY-4.0` | **Bonus Held-Out Code-Switch Eval Only** (1h SA code-switching `en, zu, xh, set, afr`). | Strictly evaluation-only; measures zero-shot code-switching transfer. |

---

## 5. Evaluation Design (What Makes This Portfolio-Grade)

To stand out for senior/higher-band South African MLE & Speech AI roles, report **four dimensions** rather than a single aggregate WER:

1. **Standard Per-Language WER & CER** across all 13 languages on strictly speaker-disjoint held-out splits:
   - `basis-click-speech` held-out speakers (`zu, xh, ss, nd, naq`)
   - `NCHLT` speaker-disjoint held-out test (`all 11 SA langs`)
   - `FLEURS` official test (`af_za, zu_za, xh_za, nso_za`)
2. **Click-Consonant CER (Signature Metric!):**
   - Character error rate / recall computed specifically over click graphemes:
     - Nguni & Sesotho click letters (`c, q, x` and aspirated/voiced/nasal digraphs/trigraphs like `ch, gc, nc, ngc, qh, gq, nq, ngq, xh, gx, nx, ngx`)
     - Khoekhoegowab click symbols (`ǀ, ǁ, ǃ, ǂ` or dataset-verified orthography)
   - Demonstrates domain mastery of Southern African phonetics—not generic fine-tuning.
3. **8 kHz Telephony Robustness (`Lwazi-8k`):**
   - Side-by-side WER/CER on real 8 kHz phone audio (`Lwazi` held-out speakers) comparing clean-only vs telephony-augmented checkpoints and baselines.
4. **CPU Production Telemetry:**
   - Model size on disk (FP32 PyTorch vs FP32 ONNX vs INT8 ONNX)
   - CPU Real-Time Factor (RTF), p50 & p95 latency on 5s and 15s clips, peak RAM (MB), and INT8 accuracy delta.

### Required Baselines (Run on Identical Test Splits)

| Model | Params | Languages Covered | Why Benchmark Against It |
|---|---:|---|---|
| `hf-audio/omniasr-ctc-300m-v2` (Zero-Shot Base) | 325M | 1,600+ | Exact before/after ablation proving fine-tuning gain across all 13 langs & clicks |
| `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo` | 809M | 7 SA langs | Current SA community reference (note: check `transformers` `extra_special_tokens` compatibility fix) |
| `uctnlp/omniASR-CTC-300M-v2-Zulu-All` | 325M | `zul` only | Direct single-language 300M peer on isiZulu |
| **`click-asr-omni-300m` v0.1 (Stage 1: Click-Only)** | 325M | 5 click langs | Reproduces Basis's unpublished click-speech results cleanly |
| **`click-asr-omni-300m` v1.0 (Stage 2: 13-Lang + 8kHz)** | 325M | **13 Southern African langs** | Final release (PyTorch + INT8 ONNX) |

---

## 6. Compute Budget & Execution Playbook ($12.00 on Lium)

**Core Rule:** Spend **$0.00 of Lium credit on debugging, data exploration, or writing code.** All code, unit tests, manifest builders, and a 2-step CPU smoke test run locally on your Mac first. A Lium GPU pod should only be booted when a tested, resumable script is ready to run, and **every checkpoint & eval JSON must auto-push to Hugging Face Hub** so ephemeral pod shutdown never loses work.

### Target Lium GPU Sizing
- `omniASR-CTC-300M-v2` (~325M params) trains comfortably in `bf16` + gradient checkpointing on a **single 24 GB GPU (RTX 4090 / A10G / L4)** or **48–80 GB GPU (A6000 / L40S / A100)** depending on live Lium hourly spot pricing.
- **Check live Lium rates before launching** (typically ~$0.30–$0.65/hr for 1x RTX 4090 24GB or ~$1.10–$1.80/hr for 1x A100 80GB). A single RTX 4090 (24 GB, fast FP16/BF16 Tensor Cores) usually gives the **best steps-per-dollar** for a 325M CTC model.
- **Disk sizing:** Attach/request at least **100–150 GB** scratch disk (enough for `NCHLT` 53 GB + `basis-click-speech` scripted subset ~25–30 GB + `Swivuriso` capped slice ~15 GB + checkpoints).

### Phased Budget Allocation ($12.00 Total)

| Phase | Where It Runs | Est. GPU Time (RTX 4090 equiv.) | Est. Lium Cost | Concrete Deliverable |
|---|---|---:|---:|---|
| **Phase 0: Prep, Harness & Smoke Test** | Local Mac (CPU/MPS) | 0 hrs | **$0.00** | HF access requests submitted; repo scaffolded (`uv`); text normalizer & Click-CER scorer unit-tested; `NCHLT` + `Lwazi` + `FLEURS` speaker-disjoint manifests verified; 2-step CPU forward/backward smoke test passes on `hf-audio/omniasr-ctc-300m-v2`. |
| **Phase 1: Zero-Shot Baseline Eval** | Lium 1x 24GB GPU | ~1.5–2.0 hrs | **$0.75 – $1.25** | Exact baseline WER/CER/Click-CER/Lwazi-8k JSON + Markdown table for base `omniASR-CTC-300M-v2`, `za-anv-multilingual-whisper-v3-turbo`, and `uctnlp` Zulu-300M. Pushed to git/HF. |
| **Phase 2: Stage 1 Click-Anchor Run (`v0.1`)** | Lium 1x 24GB GPU | ~3.0–5.0 hrs | **$1.50 – $2.75** | Fine-tune `omniASR-CTC-300M-v2` on `basis-click-speech` (~102h train / 5 click langs, 3–5 epochs, `bf16`, SpecAugment). Verify sharp CER drop on `naq, ss, nd, zu, xh` (reproducing Basis's unpublished breakthrough). Push `v0.1` checkpoint to HF Hub! |
| **Phase 3: Stage 2 Full 13-Lang + 8kHz Run (`v1.0`)** | Lium 1x 24GB–48GB GPU | ~7.0–10.0 hrs | **$4.00 – $5.50** | Temperature-balanced (`alpha = 0.5`) 13-language mix (~250–350h curated across `basis-click-speech` + `NCHLT` + capped `Swivuriso` + `Lwazi` train) with **20% on-the-fly 8 kHz telephony augmentation** + SpecAugment. Save best dev checkpoint every 0.5 epoch to HF Hub. |
| **Phase 4: Final Eval + INT8 ONNX Export** | Lium GPU (eval) + Local Mac (CPU ONNX bench) | ~1.0–1.5 hrs | **$0.50 – $1.00** | Full 13-language eval suite (PyTorch vs FP32 ONNX vs INT8 ONNX), Click-CER breakdown, `Lwazi-8k` telephony table, CPU RTF/p95/RAM benchmarks via `fast-omniasr`/`sherpa-onnx`, and failure-mode error audit. |
| **Safety Buffer (1 Retry / Hyperparam Fix)** | Lium | ~2.0–4.0 hrs | **$1.50 – $3.00** | Reserved for LR/layer-freezing ablation, vocab fix, or resuming a dropped pod. |
| **TOTAL** | — | **~15–22 hrs** | **<= $12.00** | Shipped Apache-2.0 weights, INT8 ONNX, eval tables, HF Space, and technical post. |

---

## 7. Day-0 Unblocked Workflow (Do NOT Wait for `basis-click-speech` Approval!)

Because `basis-ai/basis-click-speech` requires manual human review on Hugging Face (can take hours to a few days), execute in parallel from minute 1:

1. **Minute 1 (Manual Action on Hugging Face):**
   - Submit access requests for `basis-ai/basis-click-speech` (for this project) AND `basis-ai/basis-conversations-1500` + `basis-ai/basis-global-emotions` (for Projects #2 and #3 later).
   - Click-accept gated terms on `dsfsi-anv/za-african-next-voices` (and `-compressed`) + `ODYSSEYAILABS/odyssey-sa-voice-corpus-v0.1`.
2. **Immediately Start Phase 0 (100% Unblocked):**
   - Verify `hf-audio/omniasr-ctc-300m-v2` loads cleanly in your local `transformers` install and inspect its tokenizer/character vocabulary against all 13 language orthographies.
   - Build and unit-test the **text normalizer**, **Click-Consonant CER metric**, **speaker-disjoint splitter**, and **8 kHz telephony augmentation module** using instant-access `google/fleurs`, `rareRabbit/lwazi-asr-corpus-compressed`, and `dsfsi-anv/multilingual-nchlt-dataset`.
   - Run Phase 1 zero-shot baselines on `NCHLT` + `Lwazi` + `FLEURS` immediately if `basis-click-speech` is still pending, then fold `basis-click-speech` in the moment access is approved.

---

## 8. Training Recipe Starting Point (CTC Best Practices)

Verify exact parameter names against `hf-audio/omniasr-ctc-300m-v2` in Phase 0, then start from these proven Wav2Vec2/OmniASR CTC fine-tuning defaults:

- **Precision & Memory:** `bf16=True`, `gradient_checkpointing=True`, dynamic length bucketing (`group_by_length=True`), audio duration filter `0.5s <= dur <= 20.0s` (prevents OOM spikes on single 24 GB GPUs).
- **Effective Batch Size:** Target ~64–128 seconds of audio per step (or batch size 16–32 via `gradient_accumulation_steps`), keeping step times fast and gradients stable across 13 languages.
- **Optimizer & Schedule:** `AdamW` (`weight_decay=0.01`), cosine decay with 10% linear warmup:
  - Feature extractor / CNN frontend: **frozen** (standard Wav2Vec2/OmniASR stability practice).
  - Transformer encoder + CTC head: LR `3e-5` to `5e-5` for full fine-tune (verify whether CTC head already covers all 13-language tokens; if adding new Khoekhoegowab click tokens, warm up the LM/CTC head at higher LR for 200–500 steps first!).
- **Regularization (Critical for 119h–350h):**
  - SpecAugment time & channel masking enabled (`mask_time_prob ~ 0.05`, `mask_feature_prob ~ 0.004–0.008`)
  - LayerDrop (`0.05`–`0.1`) if supported by the checkpoint config
  - On-the-fly telephony degradation (Stage 2 only, `p=0.20`): 8 kHz resample + mu-law companding + mild additive noise (`SNR 10–25 dB`)
- **Language Balancing (Stage 2):** Temperature sampling (`p_i proportional to h_i^0.5`) so 13h languages (`nd, ss, naq`) are not drowned out by 50h+ languages (`zu, xh, afr, eng`).
- **Crash-Proof Checkpointing (Lium Discipline):**
  - Log metrics every 50 steps (`wandb` free tier or local JSONL synced to HF).
  - Evaluate dev CER + Click-CER every 0.5 epoch.
  - Keep `save_total_limit=2` locally and automatically `push_to_hub` on every new best dev CER (private staging repo until final release).

---

## 9. Planned Repository Architecture (No Code Created Yet)

When starting implementation in the next session, scaffold cleanly under `click-asr-omni-300m/`:

```text
click-asr-omni-300m/
├── README.md                     # This spec (evolves into the public project README)
├── pyproject.toml                # uv-managed deps (torch, transformers, datasets, jiwer, onnxruntime, soundfile)
├── configs/
│   ├── stage1_click_anchor.yaml  # 5 click langs (basis-click-speech)
│   └── stage2_sa13_telephony.yaml# 13 langs + 8kHz telephony mix
├── src/click_asr/
│   ├── data/
│   │   ├── normalize.py          # Unicode NFC, [cue] stripping, orthography & click checks
│   │   ├── splits.py             # Strictly speaker-disjoint splitters (Basis, NCHLT, Lwazi, Swivuriso)
│   │   └── augment.py            # 8kHz G.711/narrowband telephony + SNR noise augmentation
│   ├── eval/
│   │   ├── metrics.py            # WER, CER, Click-Consonant CER (Nguni c/q/x + Khoekhoe clicks)
│   │   └── evaluate.py           # Unified runner for PyTorch, Whisper baseline, and ONNX models
│   ├── train/
│   │   └── train_ctc.py          # Resumable HF Trainer / PyTorch CTC loop with HF Hub checkpoint sync
│   └── export/
│       ├── to_onnx.py            # FP32 + INT8 ONNX export compatible with fast-omniasr / sherpa-onnx
│       └── bench_cpu.py          # CPU RTF, p50/p95 latency, and peak RAM benchmark
├── scripts/
│   ├── prepare_manifests.py      # Builds deterministic JSONL manifests + vocab audit report
│   └── lium_setup.sh             # Fast reproducible pod bootstrap (<3 min setup on fresh Lium GPU)
├── tests/
│   ├── test_normalize.py         # Verifies [sigh]/[tongue click] stripping & diacritic preservation
│   ├── test_splits.py            # Guarantees zero speaker_id overlap across train/dev/test
│   └── test_click_metrics.py     # Unit tests Click-CER calculations on synthetic click errors
└── results/
    └── baselines/                # Saved JSON & Markdown eval tables (committed to git)
```

---

## 10. Release & Career Portfolio Checklist (4-Artifact Rule)

Do not call the project "done" until all 4 artifacts are public:
- [ ] **Artifact 1 — GitHub Repo (`click-asr-omni-300m`):** Clean `uv` setup, passing `pytest` suite (zero speaker leakage), training configs, INT8 ONNX export, and reproducible eval scripts.
- [ ] **Artifact 2 — Hugging Face Model Card (`Apache-2.0`):** Per-language 13-language WER/CER table, Click-CER table, `Lwazi-8k` telephony table, head-to-head vs base `omniASR-300M-v2`, `za-anv-multilingual-whisper-v3-turbo`, and `uctnlp` Zulu-300M, CPU INT8 RTF/RAM specs, and honest **Failure Modes & Limitations** section.
- [ ] **Artifact 3 — Interactive Hugging Face Space:** Zero-GPU / CPU ONNX Gradio Space letting anyone record or upload audio in any of the 13 languages, compare **Base `omniASR-300M-v2` vs `click-asr-omni-300m`**, and toggle **8 kHz Telephony Simulation** live!
- [ ] **Artifact 4 — Technical Deep-Dive Post (LinkedIn / GitHub / Substack):** Concise engineering post highlighting the Basis click-speech reproduction, NCHLT speaker-overlap fix, Click-CER metric, 8 kHz `Lwazi` findings, and CPU INT8 deployment benchmark.

---

## 11. Immediate First-Session Handoff Prompt

When opening your next agent session inside `/Users/olaotsentshonono/Projects/ML-Models/click-asr-omni-300m`, start directly with:

> *"Read `README.md` completely. Let's execute **Phase 0 (Local Mac, $0 GPU spend)**: initialize the `uv` project structure, inspect `hf-audio/omniasr-ctc-300m-v2`'s exact `transformers` class and CTC vocabulary coverage for all 13 target languages (especially Khoekhoegowab clicks and Venda/Nguni orthography), build & unit-test `normalize.py`, `metrics.py` (including Click-Consonant CER), and `splits.py` (speaker-disjoint), and run a 2-step local CPU smoke test before we rent our first Lium pod."*
