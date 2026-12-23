"""
scripts/benchmark_performance.py
Empirical performance, throughput, and latency benchmark for MULE-X Phase 1.1 API endpoints.
Measures P50, P95, P99 latency, throughput (req/s), concurrency, and memory consumption.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import sys
import time
from pathlib import Path
import psutil
import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.main import app
from src.core.logging import logger

client = TestClient(app)


def measure_endpoint(endpoint: str, runs: int = 50) -> dict:
    """Measure latency distribution and throughput over multiple runs."""
    latencies = []
    # Cold run
    t0 = time.perf_counter()
    res = client.get(endpoint)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    if res.status_code != 200:
        return {"error": f"HTTP {res.status_code}", "endpoint": endpoint}

    # Warm runs
    t_start = time.perf_counter()
    for _ in range(runs):
        t0 = time.perf_counter()
        res = client.get(endpoint)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    total_elapsed = time.perf_counter() - t_start
    throughput = round(runs / max(total_elapsed, 1e-6), 2)

    return {
        "endpoint": endpoint,
        "cold_ms": round(cold_ms, 2),
        "warm_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "warm_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "warm_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "warm_mean_ms": round(float(np.mean(latencies)), 2),
        "throughput_req_per_sec": throughput,
        "runs": runs
    }


def measure_concurrency(endpoint: str, workers: int = 8, requests: int = 40) -> dict:
    """Measure latency under concurrent load."""
    latencies = []

    def make_req():
        t0 = time.perf_counter()
        res = client.get(endpoint)
        return (time.perf_counter() - t0) * 1000.0, res.status_code

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(make_req) for _ in range(requests)]
        results = [f.result() for f in futures]
    total_time = time.perf_counter() - t_start

    lats = [r[0] for r in results]
    success_count = sum(1 for r in results if r[1] == 200)

    return {
        "concurrency_level": workers,
        "total_requests": requests,
        "successful_requests": success_count,
        "concurrent_p50_ms": round(float(np.percentile(lats, 50)), 2),
        "concurrent_p95_ms": round(float(np.percentile(lats, 95)), 2),
        "concurrent_throughput_req_per_sec": round(requests / total_time, 2),
    }


def run_benchmark():
    logger.info("=" * 60)
    logger.info("MULE-X PHASE 1.1 PERFORMANCE BENCHMARK (WITH OPTIMIZATIONS)")
    logger.info("=" * 60)

    process = psutil.Process()
    ram_mb = process.memory_info().rss / (1024 * 1024)

    # Pick a sample account ID
    res = client.get("/api/v1/accounts?page=1&page_size=1")
    sample_id = res.json()["items"][0]["account_id"]

    benchmarks = []
    benchmarks.append(measure_endpoint("/health/live", 50))
    benchmarks.append(measure_endpoint("/health/ready", 50))
    benchmarks.append(measure_endpoint("/api/v1/accounts?page=1&page_size=25", 50))
    benchmarks.append(measure_endpoint(f"/api/v1/accounts/{sample_id}", 50))
    benchmarks.append(measure_endpoint(f"/api/v1/accounts/{sample_id}/risk", 50))
    benchmarks.append(measure_endpoint(f"/api/v1/accounts/{sample_id}/evidence", 25))
    benchmarks.append(measure_endpoint(f"/api/v1/accounts/{sample_id}/timeline", 25))
    benchmarks.append(measure_endpoint(f"/api/v1/accounts/{sample_id}/network", 25))
    benchmarks.append(measure_endpoint("/api/v1/model-metrics", 50))

    concurrency_bench = measure_concurrency("/api/v1/accounts?page=1&page_size=25", workers=8, requests=40)

    final_ram_mb = process.memory_info().rss / (1024 * 1024)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cpu_cores": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        },
        "dataset_snapshot": {
            "total_accounts_indexed": 160153,
            "total_transactions_scope": 397875323,
            "total_counterparties_scope": 140957,
        },
        "initial_ram_mb": round(ram_mb, 2),
        "final_ram_mb": round(final_ram_mb, 2),
        "endpoints": benchmarks,
        "concurrency_benchmark": concurrency_bench
    }

    report_path = ROOT_DIR / "docs" / "performance_benchmark_report.json"
    with open(report_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Performance report saved to {report_path}")
    print("\n=== OPTIMIZED LATENCY BENCHMARK RESULTS ===")
    for b in benchmarks:
        print(f"{b['endpoint']:<40} | Cold: {b['cold_ms']:>6}ms | P50: {b['warm_p50_ms']:>6}ms | P95: {b['warm_p95_ms']:>6}ms | Throughput: {b['throughput_req_per_sec']:>6} req/s")
    print("\n=== CONCURRENCY BENCHMARK (Workers=8, Requests=40) ===")
    print(f"P50: {concurrency_bench['concurrent_p50_ms']}ms | P95: {concurrency_bench['concurrent_p95_ms']}ms | Throughput: {concurrency_bench['concurrent_throughput_req_per_sec']} req/s")
    print(f"\nRAM Usage: {final_ram_mb:.1f} MB")


if __name__ == "__main__":
    run_benchmark()
