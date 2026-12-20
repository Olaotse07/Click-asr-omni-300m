---
language:
- af
- en
- nr
- nd
- nso
- ss
- st
- tn
- ts
- ve
- xh
- zu
- naq
license: apache-2.0
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: hf-audio/omniasr-ctc-300m-v2
datasets:
- basis-ai/basis-click-speech
- dsfsi-anv/multilingual-nchlt-dataset
- danielshaps/nchlt_speech_eng
- dsfsi-anv/za-african-next-voices
- rareRabbit/lwazi-asr-corpus-compressed
- voice-biomarkers/openslr-32-hq-SA-languages-Afrikaans
- openslr/librispeech_asr
- google/fleurs
tags:
- automatic-speech-recognition
- speech
- ctc
- onnx
- int8
- cpu
- south-africa
- southern-africa
- click-languages
- telephony
- omniasr
---

# click-asr-omni-300m (`v1.1`)

Single-checkpoint, Apache-2.0 multilingual CTC speech recognition model fine-tuned from [`hf-audio/omniasr-ctc-300m-v2`](https://huggingface.co/hf-audio/omniasr-ctc-300m-v2) (~325M parameters), packaged with a self-contained **`312 MB` INT8 ONNX** artifact for CPU inference.

Covers **13 Southern African languages** in one shared CTC head (no language-ID prompt or adapter switching): all **11 official South African languages** (`afr`, `eng`, `nbl`, `nso`, `sot`, `ssw`, `tsn`, `tso`, `ven`, `xho`, `zul`) plus **Khoekhoegowab (`naq`)** and **Northern/Zimbabwean Ndebele (`nde`, kept strictly separate from South African `nbl`)**.

- **Source code, configs, evaluation scripts, and raw JSON reports:** [github.com/Olaotse07/Click-asr-omni-300m](https://github.com/Olaotse07/Click-asr-omni-300m)
- **License:** Apache-2.0 (raw training audio is not redistributed; upstream dataset restrictions including Swivuriso non-TTS terms are respected).

---

## Included Artifacts

| Path | Size | Description |
|---|---:|---|
| `model.safetensors`, `config.json`, `tokenizer.json`, `processor_config.json` | `1.24 GB` | Full `v1.1` PyTorch / `transformers` (`OmniASRForCTC`) checkpoint |
| `onnx/model.int8.onnx` | **`312.18 MB`** | Dynamically quantized QUInt8 ONNX model (single self-contained CPU file) |
| `onnx/tokens.txt`, `onnx/vocab.json`, `onnx/export_report.json` | `240 KB` | Vocabulary & numerical parity verification report |
| `lm/sa_multilingual_3gram.json.gz` | `1.18 MB` | Optional leak-free 10-language Wikipedia word 3-gram LM for offline beam decoding |

---

## Benchmarks (`65,312` Speaker-Disjoint Test Utterances)

All test splits enforce zero speaker overlap (including NCHLT / Aux1 / Aux2 speaker canonicalization). `FLEURS` is strictly evaluation-only (zero `FLEURS` audio or text in training or LM construction).

### Macro Comparison: Zero-Shot vs. `v1.0` vs. `v1.1`

| Benchmark | Zero-Shot (`omniasr-300m-v2`) | Stage 2 `v1.0` | **Stage 3 `v1.1` (this release)** |
|---|---|---|---|
| **Basis Click Speech** (`n=3,482`, 5 langs) | `57.31%` WER / `16.89%` CER / `39.79%` Click | `33.87%` / `7.10%` / `17.22%` | **`33.51%` / `7.08%` / `16.77%`** |
| **Lwazi-8k Telephony** (`n=10,647`, 9 langs) | `65.29%` WER / `23.99%` CER / `61.83%` Click | `33.47%` / `7.61%` / `25.61%` | **`32.95%` / `7.48%` / `25.60%`** |
| **FLEURS** (`n=3,596`, 5 langs, eval-only) | `33.24%` WER / `8.25%` CER / `28.61%` Click | `55.64%` / `14.61%` / `32.98%` | **`40.17%` / `11.02%` / `32.94%`** |
| **NCHLT** (`n=42,198`, 10 SA langs) | `53.74%` WER / `11.99%` CER / `48.77%` Click | `17.78%` / `3.27%` / `21.86%` | `21.25%` / `3.63%` / `23.87%` |
| **NCHLT English** (`n=5,607`, `eng`) | `40.97%` WER / `11.40%` CER | `14.24%` / `3.03%` | `17.54%` / `3.66%` |

### Click-Consonant Accuracy (`v1.1`)

| Corpus / Language | Utterances | WER (%) | CER (%) | Click-Cluster CER (%) | Click-Place CER (%) | Click Recall (%) | Ref Clicks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basis `naq` (Khoekhoegowab) | 515 | 40.26 | 11.43 | 17.95 | **6.89** | **84.53** | 2,379 |
| Basis `nde` (N. Ndebele) | 287 | 24.26 | 4.39 | 16.29 | 11.74 | 87.88 | 528 |
| Basis `ssw` (siSwati) | 365 | 32.63 | 5.74 | 16.00 | 4.33 | 87.33 | 300 |
| Basis `xho` (isiXhosa) | 1,166 | 31.93 | 6.01 | 13.99 | 7.08 | 88.20 | 1,737 |
| Basis `zul` (isiZulu) | 1,149 | 38.49 | 7.82 | 19.62 | 14.05 | 84.23 | 989 |
| Lwazi-8k `nbl` (SA isiNdebele) | 1,189 | 31.73 | 6.00 | 35.64 | 29.46 | 69.80 | 404 |
| Lwazi-8k `sot` (Sesotho) | 1,190 | 32.36 | 8.94 | 31.15 | 23.77 | 79.51 | 122 |
| Lwazi-8k `ssw` (siSwati) | 1,143 | 32.49 | 6.08 | 19.17 | 10.66 | 83.62 | 647 |
| Lwazi-8k `xho` (isiXhosa) | 1,231 | 30.92 | 5.63 | 13.96 | 6.77 | 87.50 | 960 |
| Lwazi-8k `zul` (isiZulu) | 1,136 | 41.85 | 10.00 | 28.07 | 19.20 | 75.63 | 677 |

*(Zero-shot `hf-audio/omniasr-ctc-300m-v2` on Basis `naq`: `47.64%` CER, `100.00%` Click-Place CER, `0.00%` click recall on `2,379` clicks.)*

### CPU ONNX Speed & Parity (`v1.1`, 4 Threads, x86_64 Linux)

| Artifact | Size | Peak RSS | 5s p50 / p95 (RTF) | 15s p50 / p95 (RTF) |
|---|---:|---:|---:|---:|
| FP32 ONNX | `1,243.77 MB` | `2,025.54 MB` | `203.2 / 204.0 ms` (`0.0406`) | `740.9 / 742.2 ms` (`0.0494`) |
| **INT8 ONNX (`onnx/model.int8.onnx`)** | **`312.18 MB`** | **`1,256.21 MB`** | **`147.9 / 148.1 ms` (`0.0296` ≈ `33.8×` RT)** | **`612.2 / 613.8 ms` (`0.0408` ≈ `24.5×` RT)** |

- **Frame-level parity:** `frame_argmax_agreement = 1.0` for both FP32 (`max_abs_diff = 5.1e-5`) and INT8 (`max_abs_diff = 3.08`).
- **300-utt stratified Basis parity:** PyTorch BF16 `29.76%` WER / `6.22%` CER / `17.54%` Click-Cluster vs. INT8 ONNX `31.05%` WER / `6.64%` CER (`+0.42%`) / `18.55%` Click-Cluster.

---

## Training Summary

Three-stage curriculum trained on 1× NVIDIA RTX 4090 (`bf16`, frozen 7-layer CNN frontend `subsampling.conv_layers`, `ctc_zero_infinity=True`, `alpha=0.5` temperature balancing, `max_duration_sec=40.0`):

1. **Stage 1 (`v0.1`, `3,564` steps, `lr=4e-5`):** Scripted `basis-click-speech` (`93.7h`, 5 click languages).
2. **Stage 2 (`v1.0`, `29,235` steps, `lr=3e-5`):** `374,184` utterances (~`515h`) across all 13 languages (`basis-click-speech` + capped `NCHLT` + `~12h/lang` streamed `Swivuriso` + `37,345` real 8 kHz `Lwazi` clips) with `20%` on-the-fly 8 kHz narrowband + G.711 μ-law telephony augmentation.
3. **Stage 3 (`v1.1`, `1,800` steps, `lr=1.5e-5`):** Full-sentence spacing calibration (`47,191` utterances / `106.47h`) adding `openslr-32` Afrikaans (`3.25h`) and `librispeech_asr` `clean`/`train.100` (`10h`) plus balanced 13-language replay to fix the NCHLT short-fragment space-suppression bug (`FLEURS afr` WER `92.70% -> 38.72%`, `eng` `51.79% -> 33.49%`, `nso` `45.01% -> 40.53%`).

---

## Usage

### 1. Standalone CPU Inference (`onnxruntime`, no PyTorch required)

```python
import numpy as np
import onnxruntime as ort
import soundfile as sf
from huggingface_hub import hf_hub_download

onnx_path = hf_hub_download("Olaotse07/click-asr-omni-300m", "onnx/model.int8.onnx")
tokens_path = hf_hub_download("Olaotse07/click-asr-omni-300m", "onnx/tokens.txt")

id_to_tok = {}
with open(tokens_path, encoding="utf-8") as fh:
    for line in fh:
        line = line.rstrip("\n")
        if line:
            tok, tid = line.rsplit(" ", 1)
            id_to_tok[int(tid)] = tok

wav, sr = sf.read("audio_16k_mono.wav", dtype="float32")
assert sr == 16000
if wav.ndim == 2:
    wav = wav.mean(axis=1)
wav = (wav - wav.mean()) / np.sqrt(wav.var() + 1e-5)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
inp_name = sess.get_inputs()[0].name
logits = sess.run(None, {inp_name: wav[None, None, :].astype(np.float32)})[0][0]

# CTC greedy decode (blank_id = 0, literal space at ID 4)
specials = {"<pad>", "<s>", "</s>", "<unk>", "<blk>"}
out, prev = [], -1
for tid in np.argmax(logits, axis=-1).tolist():
    if tid != prev:
        prev = tid
        if tid != 0:
            tok = id_to_tok.get(tid, "")
            if tok not in specials:
                out.append(tok)
print("".join(out).strip())
```

### 2. PyTorch / Transformers (`transformers >= 5.21`, `torch >= 2.6`)

```python
import soundfile as sf
import torch
from transformers import AutoModelForCTC, AutoProcessor

repo_id = "Olaotse07/click-asr-omni-300m"
processor = AutoProcessor.from_pretrained(repo_id)
model = AutoModelForCTC.from_pretrained(repo_id, torch_dtype=torch.bfloat16).to("cuda").eval()

wav, sr = sf.read("audio_16k_mono.wav", dtype="float32")
assert sr == 16000
inputs = processor([wav], sampling_rate=16000, return_tensors="pt", padding=True)
inputs = {k: v.to("cuda") for k, v in inputs.items()}
inputs["input_values"] = inputs["input_values"].to(torch.bfloat16)

with torch.inference_mode():
    logits = model(**inputs).logits
    pred_ids = torch.argmax(logits, dim=-1)
print(processor.batch_decode(pred_ids, skip_special_tokens=True)[0])
```

---

## Intended Use, Limitations & Failure Modes

### Where `v1.1` Fits Today
- **8 kHz SA telephony & voice-agent front-ends (`ASR -> LLM -> TTS`):** Low-latency CPU inference (`~150 ms` per 5s clip on 4 threads), no GPU requirement, non-hallucinating CTC output, `3.6%–7.5%` CER across NCHLT, Basis, and Lwazi-8k.
- **Offline / edge / privacy-sensitive deployments:** Single `312 MB` Apache-2.0 file running locally (`1.26 GB` peak RAM).
- **First-pass transcription & documentation** for underserved Southern African click languages (`naq`, `nde`, `ssw`, `nbl`).

### Honest Limitations (Not Solved in `v1.1`)
- **Not verbatim human-ready text:** Raw greedy WER sits around `33%–40%` on natural full sentences (agglutinative Nguni words multiply single-letter typos into full word errors, and CTC outputs lowercase unpunctuated text with spelled-out numbers like `twentyfive` unless paired with our optional ITN post-processor).
- **Noisy spontaneous podcasts & heavy code-switching:** Trained primarily on scripted, read, and telephony audio; reverberant multi-speaker podcasts with background music and dense urban code-switching cause spacing and spelling drift.
- **NCHLT short-fragment vs. full-sentence trade-off:** In `v1.0`, `0` of `35,436` NCHLT `afr` training rows had `>= 5` words (`space% = 7.8%`), causing fused words on `FLEURS afr`. `v1.1` fixed natural `FLEURS afr` (`92.70% -> 38.72%` WER) at the cost of higher WER on short NCHLT `afr` fragments (`17.36% -> 47.06%`, CER `5.02%`; the other 9 NCHLT languages stayed within `-0.01%` to `+0.22%` CER).
- **Click efflux confusions:** Click places are detected reliably (`6.89%` Click-Place CER on `naq`), while fine efflux/voicing distinctions (`ǃ` vs `ǃg`/`ǃh`, `c` vs `q`) remain the primary click error source.
- **Out-of-domain read speech (`FLEURS`):** Zero-shot `omniasr-ctc-300m-v2` (`33.24%` WER / `8.25%` CER) still edges out `v1.1` (`40.17%` / `11.02%`) on clean FLEURS read passages.

### Planned `v2` Direction
A follow-up `v2` model family (`300M` distilled + `1B` CTC with compiled C++ subword KenLM + `1B` Audio-LLM) scaling `Swivuriso` from `<3%` (`84h`) to `~700–1,000h`, adding `MUSAN`/RIR acoustic augmentation, consensus pseudo-labeling on the `181h` untranscribed `basis-click-speech` conversations, and head-to-head benchmarking against `dsfsi-anv/za-anv-multilingual-whisper-v3-turbo` and `intronhealth/AfriSwitch`.
