"""
src/services/timeline.py
Timeline aggregation service and candidate anomaly burst window localizer.
"""
from datetime import timedelta
from typing import List, Optional
import pandas as pd
import numpy as np

from src.core.config import settings
from src.data.transactions import transaction_reader
from src.schemas.timeline import AnomalyCandidateWindow, TimelineBucket, TimelineResponse


class TimelineService:
    """Builds date-bucketed timelines and localizes anomaly burst windows."""

    def get_account_timeline(
        self,
        account_id: str,
        frequency: str = "daily"
    ) -> TimelineResponse:
        """
        Aggregate transaction flow into daily or weekly buckets,
        and compute candidate anomaly window based on burst density.
        """
        txns = transaction_reader.get_account_transactions(account_id, limit=settings.max_transactions_limit)

        if txns.empty:
            return TimelineResponse(
                account_id=account_id,
                bucket_frequency=frequency,
                total_buckets=0,
                earliest_transaction=None,
                latest_transaction=None,
                buckets=[],
                candidate_window=None
            )

        txns["ts"] = pd.to_datetime(txns["transaction_timestamp"], errors="coerce")
        txns = txns.dropna(subset=["ts"]).sort_values(by="ts")

        earliest = str(txns["ts"].min())
        latest = str(txns["ts"].max())

        # Date truncation bucket
        freq_code = "W" if frequency.lower() == "weekly" else "D"
        txns["bucket_date"] = txns["ts"].dt.to_period(freq_code).dt.start_time.dt.strftime("%Y-%m-%d")

        buckets_list = []
        for b_date, grp in txns.groupby("bucket_date"):
            credits = grp[grp["txn_type"] == "C"]["amount"].abs().sum()
            debits = grp[grp["txn_type"] == "D"]["amount"].abs().sum()
            c_cnt = int((grp["txn_type"] == "C").sum())
            d_cnt = int((grp["txn_type"] == "D").sum())

            buckets_list.append(TimelineBucket(
                date=str(b_date),
                credit_amount=round(float(credits), 2),
                debit_amount=round(float(debits), 2),
                credit_count=c_cnt,
                debit_count=d_cnt,
                net_flow=round(float(credits - debits), 2),
                end_of_period_balance=None
            ))

        buckets_list.sort(key=lambda b: b.date)

        # Anomaly Candidate Window Detection (Sliding Window Density)
        candidate_window = self._detect_candidate_window(txns)

        return TimelineResponse(
            account_id=account_id,
            bucket_frequency=frequency,
            total_buckets=len(buckets_list),
            earliest_transaction=earliest,
            latest_transaction=latest,
            buckets=buckets_list,
            candidate_window=candidate_window
        )

    def _detect_candidate_window(self, txns: pd.DataFrame) -> Optional[AnomalyCandidateWindow]:
        """
        Sliding 21-30 day window search to identify the peak burst density interval.
        Explicitly marked as 'anomaly_candidate' and 'ground_truth_verified: False'.
        """
        if len(txns) < 3:
            return None

        times = txns["ts"].tolist()
        vols = txns["amount"].abs().tolist()
        n = len(times)

        best_start = times[0]
        best_end = times[-1]
        best_score = -1.0
        best_count = 0
        best_vol = 0.0

        for window_days in [21, 30]:
            window_delta = timedelta(days=window_days)
            for i in range(n):
                cutoff = times[i] + window_delta
                j = i
                curr_vol = 0.0
                while j < n and times[j] <= cutoff:
                    curr_vol += vols[j]
                    j += 1
                cnt = j - i
                if cnt < 2:
                    continue
                actual_days = max(1, (times[j - 1] - times[i]).days)
                # Density score formula: (count^1.5 * log(1 + vol)) / days
                score = (cnt ** 1.5) * np.log1p(curr_vol) / actual_days
                if score > best_score:
                    best_score = score
                    best_start = times[i]
                    best_end = times[j - 1]
                    best_count = cnt
                    best_vol = curr_vol

        span_days = max(1, (best_end - best_start).days)
        # Normalize score into [0.0, 1.0] confidence
        confidence = float(np.clip(best_score / 150.0, 0.1, 0.99))

        return AnomalyCandidateWindow(
            start_date=best_start.strftime("%Y-%m-%dT%H:%M:%S"),
            end_date=best_end.strftime("%Y-%m-%dT%H:%M:%S"),
            duration_days=span_days,
            window_type="anomaly_candidate",
            detection_method="rolling_transaction_density",
            ground_truth_verified=False,
            confidence_score=round(confidence, 3),
            burst_transaction_count=best_count,
            burst_volume=round(best_vol, 2)
        )


timeline_service = TimelineService()
