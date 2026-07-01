"""
Benchmark latency, peak RAM, and model size.

Usage:
    python benchmark.py                       # Benchmark on data/ images
    python benchmark.py --image test.jpg      # Single image benchmark
    python benchmark.py --n-runs 50           # Number of timing runs
"""

import os
import sys
import argparse
import time
import tracemalloc
import numpy as np

from predict import predict
from utils import get_image_paths, MODEL_PATH


def benchmark_latency(image_path: str, n_runs: int = 20) -> dict:
    _ = predict(image_path)

    latencies = []
    for _ in range(n_runs):
        start = time.perf_counter()
        predict(image_path)
        elapsed = (time.perf_counter() - start) * 1000
        latencies.append(elapsed)

    lat = np.array(latencies)
    return {
        "mean_ms": float(lat.mean()),
        "median_ms": float(np.median(lat)),
        "std_ms": float(lat.std()),
        "min_ms": float(lat.min()),
        "max_ms": float(lat.max()),
        "p95_ms": float(np.percentile(lat, 95)),
        "p99_ms": float(np.percentile(lat, 99)),
        "n_runs": n_runs,
    }


def benchmark_memory(image_path: str) -> dict:
    tracemalloc.start()
    _ = predict(image_path)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "current_mb": current / (1024 * 1024),
        "peak_mb": peak / (1024 * 1024),
    }


def benchmark_model_size() -> dict:
    if not os.path.exists(MODEL_PATH):
        return {"size_kb": 0, "size_mb": 0}

    size = os.path.getsize(MODEL_PATH)
    return {
        "size_kb": size / 1024,
        "size_mb": size / (1024 * 1024),
    }


def full_benchmark(image_path: str = None, n_runs: int = 20):
    if image_path is None:
        data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
        for sub in ["real", "screen"]:
            d = os.path.join(data_dir, sub)
            if os.path.isdir(d):
                paths = get_image_paths(d)
                if paths:
                    image_path = paths[0]
                    break

    if image_path is None or not os.path.exists(image_path):
        print("Error: No image found for benchmarking", file=sys.stderr)
        sys.exit(1)

    print(f"{'=' * 60}")
    print("BENCHMARK REPORT")
    print(f"{'=' * 60}")
    print(f"  Image: {os.path.basename(image_path)}")
    print(f"  Runs:  {n_runs}")

    lat = benchmark_latency(image_path, n_runs)
    print(f"\n  LATENCY:")
    print(f"    Mean:   {lat['mean_ms']:.1f} ms")
    print(f"    Median: {lat['median_ms']:.1f} ms")
    print(f"    Std:    {lat['std_ms']:.1f} ms")
    print(f"    Min:    {lat['min_ms']:.1f} ms")
    print(f"    Max:    {lat['max_ms']:.1f} ms")
    print(f"    P95:    {lat['p95_ms']:.1f} ms")
    print(f"    P99:    {lat['p99_ms']:.1f} ms")

    mem = benchmark_memory(image_path)
    print(f"\n  MEMORY:")
    print(f"    Current: {mem['current_mb']:.1f} MB")
    print(f"    Peak:    {mem['peak_mb']:.1f} MB")

    model = benchmark_model_size()
    print(f"\n  MODEL SIZE:")
    print(f"    {model['size_kb']:.1f} KB ({model['size_mb']:.2f} MB)")

    images_per_second = 1000.0 / lat["mean_ms"] if lat["mean_ms"] > 0 else 0
    cost_per_million = 0.0
    print(f"\n  THROUGHPUT:")
    print(f"    {images_per_second:.0f} images/sec (single-threaded)")
    print(f"\n  COST:")
    print(f"    On-device: $0.00 (runs on phone CPU)")
    if images_per_second > 0:
        hours_per_million = 1_000_000 / (images_per_second * 3600)
        cost_per_million = hours_per_million * 0.10
        print(f"    Cloud (c2-standard-4 @ $0.10/hr): ~${cost_per_million:.2f} per million images")

    return {"latency": lat, "memory": mem, "model_size": model}


def main():
    parser = argparse.ArgumentParser(description="Benchmark screen recapture detector")
    parser.add_argument("--image", default=None)
    parser.add_argument("--n-runs", type=int, default=20)
    args = parser.parse_args()

    full_benchmark(args.image, args.n_runs)


if __name__ == "__main__":
    main()
