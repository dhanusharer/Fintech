"""
scripts/verify_pilot_e2e.py
End-to-end automated integration regression test for M2.8 Investigator Pilot.
Tests all 10 endpoints for ACCT_156301, ACCT_006862, and ACCT_073424.
"""
import sys
import time
import urllib.request
import json

BASE_URL = "http://127.0.0.1:8000"
ACCOUNTS = ["ACCT_156301", "ACCT_006862", "ACCT_073424"]

ENDPOINTS = [
    ("", "Account Dossier Profile"),
    ("/risk", "Risk Assessment & Attribution"),
    ("/evidence", "Evidence Report & Indicators"),
    ("/evidence-manifest", "Typed Evidence Assertions Manifest"),
    ("/observability", "Relationship Observability Profile"),
    ("/verification-actions", "Deterministic Next Verification Actions"),
    ("/sensitivity-runs", "Visibility Sensitivity Scenarios"),
    ("/replay-manifest", "Cryptographic Decision Replay Manifest"),
    ("/timeline", "Chronological Activity Timeline"),
    ("/network", "Bipartite Counterparty Graph"),
]

def main():
    print(f"Starting MULE-X M2.8 Automated Integration Verification against {BASE_URL}...")
    start_time = time.time()
    total_tests = 0
    passed_tests = 0
    failed_tests = 0
    test_logs = []

    # 1. Global Endpoints
    global_endpoints = [
        ("/health/live", "Liveness Probe"),
        ("/health/ready", "Readiness Probe"),
        ("/api/v1/accounts?page=1&page_size=20", "Triage Queue Pagination"),
        ("/api/v1/model-metrics", "Model Performance Metrics"),
    ]

    for ep, desc in global_endpoints:
        total_tests += 1
        url = f"{BASE_URL}{ep}"
        t0 = time.time()
        try:
            req = urllib.request.urlopen(url, timeout=10)
            status = req.getcode()
            elapsed_ms = (time.time() - t0) * 1000.0
            data = json.loads(req.read().decode("utf-8"))
            if status == 200:
                passed_tests += 1
                test_logs.append(f"[PASS] Global {ep} ({desc}): Status 200 [{elapsed_ms:.1f}ms]")
            else:
                failed_tests += 1
                test_logs.append(f"[FAIL] Global {ep} ({desc}): Status {status}")
        except Exception as e:
            failed_tests += 1
            test_logs.append(f"[FAIL] Global {ep} ({desc}): Error {str(e)}")

    # 2. Pilot Account Endpoints
    for acc in ACCOUNTS:
        print(f"Verifying Pilot Account: {acc}...")
        for ep, desc in ENDPOINTS:
            total_tests += 1
            url = f"{BASE_URL}/api/v1/accounts/{acc}{ep}"
            t0 = time.time()
            try:
                req = urllib.request.urlopen(url, timeout=10)
                status = req.getcode()
                elapsed_ms = (time.time() - t0) * 1000.0
                data = json.loads(req.read().decode("utf-8"))
                if status == 200:
                    passed_tests += 1
                    test_logs.append(f"[PASS] {acc}{ep} ({desc}): Status 200 [{elapsed_ms:.1f}ms]")
                else:
                    failed_tests += 1
                    test_logs.append(f"[FAIL] {acc}{ep} ({desc}): Status {status}")
            except Exception as e:
                failed_tests += 1
                test_logs.append(f"[FAIL] {acc}{ep} ({desc}): Error {str(e)}")

    total_duration = time.time() - start_time
    print(f"\nCompleted {total_tests} API tests in {total_duration:.2f}s.")
    print(f"Passed: {passed_tests} / {total_tests} | Failed: {failed_tests}")

    summary_file = "output/m28_e2e_results.json"
    with open(summary_file, "w") as f:
        json.dump({
            "total_tests": total_tests,
            "passed": passed_tests,
            "failed": failed_tests,
            "duration_seconds": round(total_duration, 3),
            "logs": test_logs,
        }, f, indent=2)

    print(f"Saved E2E results to {summary_file}")
    if failed_tests > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()
