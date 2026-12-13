"""CPU production telemetry benchmark for FP32 and INT8 ONNX models.

Measures:
- Model size on disk (MB)
- Real-Time Factor (RTF = inference_time / audio_duration)
- p50 & p95 latency (ms) on 5s and 15s audio clips
- Peak process RSS RAM (MB)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def benchmark_onnx_cpu(
    onnx_path: str | Path,
    *,
    durations_sec: tuple[float, ...] = (5.0, 15.0),
    num_warmup: int = 2,
    num_runs: int = 10,
    num_threads: int = 4,
    sample_rate: int = 16000,
) -> dict[str, object]:
    """Benchmark an ONNX CTC graph on CPU across target clip durations."""
    model_path = Path(onnx_path)
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX file not found: {model_path}")

    size_mb = model_path.stat().st_size / (1024 * 1024)
    # Include external `.onnx.data` file if present
    ext_data = Path(f"{model_path}.data")
    if ext_data.exists():
        size_mb += ext_data.stat().st_size / (1024 * 1024)

    rss_before = _rss_mb()
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_rank = len(input_meta.shape)
    output_name = session.get_outputs()[0].name

    rng = np.random.default_rng(42)
    peak_rss = max(rss_before, _rss_mb())
    per_duration: dict[str, dict[str, float]] = {}

    for dur in durations_sec:
        n_samples = int(dur * sample_rate)
        wav_shape = (1, 1, n_samples) if input_rank == 3 else (1, n_samples)
        wav = rng.standard_normal(wav_shape).astype(np.float32)

        for _ in range(num_warmup):
            session.run([output_name], {input_name: wav})
            peak_rss = max(peak_rss, _rss_mb())

        latencies_sec: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            session.run([output_name], {input_name: wav})
            latencies_sec.append(time.perf_counter() - t0)
            peak_rss = max(peak_rss, _rss_mb())

        arr = np.array(latencies_sec, dtype=np.float64)
        mean_sec = float(np.mean(arr))
        p50_sec = float(np.percentile(arr, 50))
        p95_sec = float(np.percentile(arr, 95))
        per_duration[f"{dur:.0f}s"] = {
            "mean_ms": round(mean_sec * 1000.0, 2),
            "p50_ms": round(p50_sec * 1000.0, 2),
            "p95_ms": round(p95_sec * 1000.0, 2),
            "mean_rtf": round(mean_sec / dur, 4),
            "p50_rtf": round(p50_sec / dur, 4),
            "p95_rtf": round(p95_sec / dur, 4),
        }

    return {
        "onnx_path": str(model_path),
        "model_size_mb": round(size_mb, 2),
        "num_threads": num_threads,
        "cpu_platform": platform.processor() or platform.machine(),
        "os": platform.platform(),
        "peak_rss_mb": round(peak_rss, 2),
        "rss_delta_mb": round(peak_rss - rss_before, 2),
        "benchmarks": per_duration,
    }


def format_benchmark_markdown(results: list[dict[str, object]]) -> str:
    """Format one or more benchmark dicts into a comparison Markdown table."""
    lines = [
        "## CPU Production Telemetry",
        "",
        "| Model | Disk Size (MB) | Threads | Peak RAM (MB) | 5s p50 (ms) | 5s p95 (ms) | 5s RTF | 15s p50 (ms) | 15s p95 (ms) | 15s RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        name = Path(str(r["onnx_path"])).name
        benches: dict[str, dict[str, float]] = r["benchmarks"]  # type: ignore[assignment]
        b5 = benches.get("5s", {})
        b15 = benches.get("15s", {})
        lines.append(
            f"| `{name}` | {r['model_size_mb']} | {r['num_threads']} | {r['peak_rss_mb']} | "
            f"{b5.get('p50_ms', '—')} | {b5.get('p95_ms', '—')} | {b5.get('p50_rtf', '—')} | "
            f"{b15.get('p50_ms', '—')} | {b15.get('p95_ms', '—')} | {b15.get('p50_rtf', '—')} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CPU ONNX CTC latency, RTF, and RAM.")
    parser.add_argument("--onnx", nargs="+", required=True, type=Path, help="One or more .onnx files.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = [
        benchmark_onnx_cpu(
            p,
            num_threads=args.threads,
            num_runs=args.runs,
            num_warmup=args.warmup,
        )
        for p in args.onnx
    ]
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(format_benchmark_markdown(results))


if __name__ == "__main__":
    main()
