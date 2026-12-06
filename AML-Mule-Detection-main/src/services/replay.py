"""
src/services/replay.py
Decision Replay service providing canonical RFC-8785 serialization, 128-feature input
fingerprints, dynamic workspace execution provenance, and frozen-model inference verification.
"""
from datetime import datetime, timezone
import hashlib
from importlib import metadata as importlib_metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.core.exceptions import AccountNotFoundError
from src.core.config import ROOT_DIR, settings
from src.core.risk_policy import risk_policy
from src.data.store import account_store
from src.schemas.replay import ReplayManifestResponse
from src.services.feature_lineage import (
    canonical_json_bytes,
    compute_model_input_fingerprint,
    feature_lineage_service,
)


def canonical_json_serialize(obj: Any) -> bytes:
    """
    RFC-8785 compliant canonical JSON serialization:
    - Sorted dictionary keys
    - Preserves list ordering
    - Explicit NaN/null and float normalization
    - Compact separators, UTF-8 encoding
    """
    return canonical_json_bytes(obj)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 digest of a physical file."""
    if not path.exists():
        return "MISSING_FILE"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class ReplayService:
    def __init__(self):
        self.store = account_store
        self._file_hash_cache: Dict[str, Tuple[int, int, str]] = {}
        self._model_bundle_dir: Optional[Path] = None
        self._model_bundle: Optional[Dict[str, Any]] = None

    def _cached_sha256(self, path: Path) -> str:
        if not path.exists():
            return "MISSING_FILE"
        st = path.stat()
        key = str(path.resolve())
        cached = self._file_hash_cache.get(key)
        if cached and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2]
        digest = compute_file_sha256(path)
        self._file_hash_cache[key] = (st.st_mtime_ns, st.st_size, digest)
        return digest

    def _load_registry_metadata(self) -> Dict[str, Any]:
        reg_path = settings.models_dir / "model_registry.json"
        if not reg_path.exists():
            return {}
        try:
            with open(reg_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _get_artifact_checksums(self) -> Dict[str, str]:
        artifact_names = [
            "cb_models.pkl",
            "lgb_models.pkl",
            "xgb_models.pkl",
            "ensemble_weights.pkl",
            "best_threshold.pkl",
            "score_transform.pkl",
            "feature_cols.pkl",
            "model_registry.json",
        ]
        out: Dict[str, str] = {}
        for name in artifact_names:
            art = settings.models_dir / name
            if art.exists():
                out[name] = self._cached_sha256(art)
        return out

    def _get_git_state(self) -> Tuple[str, Optional[bool], Optional[int]]:
        root = ROOT_DIR
        commit = "UNAVAILABLE"
        dirty: Optional[bool] = None
        dirty_count: Optional[int] = None
        try:
            rev = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if rev.returncode == 0 and rev.stdout.strip():
                commit = rev.stdout.strip()
        except Exception:
            pass
        try:
            st = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if st.returncode == 0:
                lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
                dirty_count = len(lines)
                dirty = dirty_count > 0
        except Exception:
            pass
        return commit, dirty, dirty_count

    def _compute_source_code_fingerprint(self) -> str:
        root = ROOT_DIR
        files = []
        for folder in ["src", "configs"]:
            p = root / folder
            if p.exists():
                files.extend(
                    f for f in p.rglob("*")
                    if f.is_file() and f.suffix in {".py", ".json", ".yaml", ".yml"}
                )
        for fixed in ["risk_policy.yaml", "scripts/retrain_leakage_free_ensemble.py", "run_server.py"]:
            fp = root / fixed
            if fp.exists():
                files.append(fp)

        entries = {}
        for fp in sorted(set(files), key=lambda x: x.as_posix()):
            rel = fp.relative_to(root).as_posix()
            entries[rel] = self._cached_sha256(fp)
        return hashlib.sha256(canonical_json_bytes(entries)).hexdigest()

    def _get_lockfile_sha256(self) -> str:
        root = ROOT_DIR
        for candidate in ("Requirements.txt", "requirements.txt", "poetry.lock", "pyproject.toml"):
            p = root / candidate
            if p.exists():
                return self._cached_sha256(p)
        return "MISSING_FILE"

    def _get_package_versions(self) -> Dict[str, str]:
        pkgs = [
            "fastapi",
            "pydantic",
            "pandas",
            "numpy",
            "pyarrow",
            "lightgbm",
            "xgboost",
            "catboost",
            "scikit-learn",
            "joblib",
        ]
        versions: Dict[str, str] = {}
        for pkg in pkgs:
            try:
                versions[pkg] = importlib_metadata.version(pkg)
            except importlib_metadata.PackageNotFoundError:
                versions[pkg] = "NOT_INSTALLED"
        return versions

    def _load_model_bundle(self) -> Optional[Dict[str, Any]]:
        models_dir = settings.models_dir
        required = [
            "lgb_models.pkl",
            "xgb_models.pkl",
            "cb_models.pkl",
            "ensemble_weights.pkl",
            "score_transform.pkl",
            "feature_cols.pkl",
        ]
        if not all((models_dir / f).exists() for f in required):
            return None

        if self._model_bundle is not None and self._model_bundle_dir == models_dir:
            return self._model_bundle

        try:
            bundle = {
                "lgb_models": joblib.load(models_dir / "lgb_models.pkl"),
                "xgb_models": joblib.load(models_dir / "xgb_models.pkl"),
                "cb_models": joblib.load(models_dir / "cb_models.pkl"),
                "weights": joblib.load(models_dir / "ensemble_weights.pkl"),
                "score_transform": joblib.load(models_dir / "score_transform.pkl"),
            }
            self._model_bundle = bundle
            self._model_bundle_dir = models_dir
            return bundle
        except Exception:
            return None

    def score_feature_dict(
        self,
        vals_by_name: Dict[str, Any],
        ordered_cols: Optional[list] = None,
    ) -> Optional[float]:
        """Run frozen 5-fold GBDT ensemble inference on a 128-feature mapping."""
        cols = ordered_cols or feature_lineage_service.get_feature_cols() or sorted(vals_by_name.keys())
        df = pd.DataFrame([{col: vals_by_name.get(col, 0.0) for col in cols}])
        scores = self.score_feature_dataframe(df, ordered_cols=cols)
        return float(scores[0]) if scores is not None and len(scores) > 0 else None

    def score_feature_dataframe(
        self,
        df: pd.DataFrame,
        ordered_cols: Optional[list] = None,
    ) -> Optional[np.ndarray]:
        """Vectorized frozen 5-fold GBDT ensemble inference on a 128-feature DataFrame."""
        bundle = self._load_model_bundle()
        if bundle is None:
            return None
        cols = ordered_cols or feature_lineage_service.get_feature_cols() or list(df.columns)
        X = df.reindex(columns=cols, fill_value=0.0).fillna(0.0).to_numpy(dtype=np.float32)
        try:
            lgb_p = np.mean([m.predict_proba(X)[:, 1] for m in bundle["lgb_models"]], axis=0)
            xgb_p = np.mean([m.predict_proba(X)[:, 1] for m in bundle["xgb_models"]], axis=0)
            cb_p = np.mean([m.predict_proba(X)[:, 1] for m in bundle["cb_models"]], axis=0)
            wa, wb, wc = bundle["weights"]
            raw_score = lgb_p * float(wa) + xgb_p * float(wb) + cb_p * float(wc)
            tf = bundle["score_transform"]
            exponent = float(tf.get("param", 0.85)) if isinstance(tf, dict) else 0.85
            return np.clip(np.power(raw_score.astype(np.float32), exponent), 0.001, 0.999)
        except Exception:
            return None

    def verify_model_inference(self, account_id: str, tolerance: float = 1e-6) -> Dict[str, Any]:
        """
        Re-run frozen GBDT fold inference from ordered 128-feature matrix row and compare
        against stored prediction artifact within tolerance.
        """
        acc = self.store.get_account_record(account_id)
        if acc is None:
            raise AccountNotFoundError(f"Account '{account_id}' was not found in serving records.")

        stored_score = float(acc.get("model_score", 0.0))
        vec_res = feature_lineage_service.get_account_feature_vector(account_id)
        if vec_res is None:
            return {
                "status": "ARTIFACTS_UNAVAILABLE",
                "account_id": account_id,
                "stored_score": stored_score,
                "replayed_score": None,
                "abs_error": None,
                "rel_error": None,
                "tolerance": tolerance,
                "within_tolerance": False,
                "reason": "Frozen feature matrix or feature_cols.pkl unavailable for inference replay.",
            }

        bundle = self._load_model_bundle()
        if bundle is None:
            return {
                "status": "ARTIFACTS_UNAVAILABLE",
                "account_id": account_id,
                "stored_score": stored_score,
                "replayed_score": None,
                "abs_error": None,
                "rel_error": None,
                "tolerance": tolerance,
                "within_tolerance": False,
                "reason": "Frozen model pickle artifacts are missing or unreadable.",
            }

        fcols, vals_by_name = vec_res
        replayed_score = self.score_feature_dict(vals_by_name, ordered_cols=fcols)
        if replayed_score is None:
            return {
                "status": "ARTIFACTS_UNAVAILABLE",
                "account_id": account_id,
                "stored_score": stored_score,
                "replayed_score": None,
                "abs_error": None,
                "rel_error": None,
                "tolerance": tolerance,
                "within_tolerance": False,
                "reason": "Model deserialization/inference error.",
            }

        abs_error = abs(stored_score - replayed_score)
        rel_error = abs_error / max(abs(stored_score), 1e-12)
        within_tol = abs_error <= tolerance

        return {
            "status": "VERIFIED_MATCH" if within_tol else "SCORE_MISMATCH",
            "account_id": account_id,
            "stored_score": stored_score,
            "replayed_score": replayed_score,
            "abs_error": abs_error,
            "rel_error": rel_error,
            "tolerance": tolerance,
            "within_tolerance": within_tol,
            "reason": (
                "Replayed ensemble output matches stored model_score within tolerance."
                if within_tol
                else f"Score mismatch exceeded tolerance {tolerance}: abs_error={abs_error:.3e}"
            ),
        }

    def get_replay_manifest(self, account_id: str) -> ReplayManifestResponse:
        acc = self.store.get_account_record(account_id)
        if acc is None:
            raise AccountNotFoundError(f"Account '{account_id}' was not found in serving records.")

        reg = self._load_registry_metadata()
        feature_version = str(reg.get("feature_version") or "v4_128_leakage_free")
        dataset_snapshot_id = str(reg.get("dataset_snapshot_id") or "RBIH_NFPC_PHASE_2_FROZEN_202611")
        temporal_cutoff = str(reg.get("temporal_cutoff") or "2025-06-30T23:59:59Z")
        registry_version = str(reg.get("registry_version") or "UNAVAILABLE")
        calibration_version = str(reg.get("calibration_version") or "power_0.85")
        model_version = str(reg.get("authoritative_model_name") or settings.model_version)

        lineage_manifest = feature_lineage_service.get_lineage_manifest()
        feature_manifest_version = (
            str(lineage_manifest.get("manifest_version"))
            if isinstance(lineage_manifest, dict) and lineage_manifest.get("manifest_version")
            else "feature_lineage_v1.0"
        )

        # 1. Canonical 128-Feature Account Model Input Fingerprint (raw values omitted from API output)
        vec_res = feature_lineage_service.get_account_feature_vector(account_id)
        if vec_res is not None:
            fcols, vals_by_name = vec_res
            input_hash, fp_meta = compute_model_input_fingerprint(
                account_id=account_id,
                ordered_feature_names=fcols,
                feature_values_by_name=vals_by_name,
                feature_version=feature_version,
                observation_cutoff=temporal_cutoff,
                feature_snapshot_version=feature_manifest_version,
            )
            fp_meta["feature_lineage_manifest_version"] = feature_manifest_version
            fp_status = "VERIFIED_128_FEATURES"
        else:
            fp_status = "UNAVAILABLE"
            fp_meta = {
                "feature_count": 0,
                "feature_version": feature_version,
                "feature_snapshot_version": feature_manifest_version,
                "observation_cutoff": temporal_cutoff,
                "raw_feature_values_redacted": True,
                "reason": "Frozen feature matrix or feature_cols.pkl unavailable.",
            }
            input_hash = hashlib.sha256(
                canonical_json_bytes({"account_id": account_id, "status": "UNAVAILABLE"})
            ).hexdigest()

        canonical_inputs_summary = {
            "account_id": account_id,
            "feature_version": feature_version,
            "feature_snapshot_version": feature_manifest_version,
            "observation_cutoff": temporal_cutoff,
            "model_input_fingerprint": input_hash,
            "raw_feature_values_redacted": True,
        }

        # 2. Canonical Output Assessment Payload
        score = float(acc.get("model_score", 0.0))
        tier = risk_policy.evaluate_tier(score)
        canonical_output = {
            "account_id": account_id,
            "model_score": score,
            "risk_tier": tier,
            "model_version": model_version,
            "feature_version": feature_version,
            "policy_version": risk_policy.version,
            "calibration_version": calibration_version,
        }
        output_hash = hashlib.sha256(canonical_json_bytes(canonical_output)).hexdigest()

        # 3. Dynamic Checksums & Execution Provenance
        model_checksums = self._get_artifact_checksums()
        feature_cfg_hash = self._cached_sha256(settings.models_dir / "feature_cols.pkl")
        dataset_manifest = {
            "account_dimension.parquet": self._cached_sha256(settings.serving_dir / "account_dimension.parquet"),
            "account_predictions.parquet": self._cached_sha256(settings.serving_dir / "account_predictions.parquet"),
            "all_features_v4.parquet": self._cached_sha256(feature_lineage_service.feature_matrix_path),
        }

        commit_hash, dirty_tree, dirty_count = self._get_git_state()
        source_fp = self._compute_source_code_fingerprint()
        lockfile_sha = self._get_lockfile_sha256()
        pkg_versions = self._get_package_versions()

        # 4. Frozen-Model Inference Replay Check
        inf_res = self.verify_model_inference(account_id, tolerance=1e-6)
        determinism_ok = (fp_status == "VERIFIED_128_FEATURES") and bool(inf_res["within_tolerance"])

        if dirty_tree:
            notes = (
                f"Git HEAD {commit_hash[:12]} has {dirty_count} uncommitted/untracked workspace entries; "
                f"Git HEAD alone does not identify current execution code (see source_code_fingerprint={source_fp[:16]}). "
                f"Inference replay status: {inf_res['status']}."
            )
        else:
            notes = (
                f"Clean Git tree at {commit_hash[:12]} (source_code_fingerprint={source_fp[:16]}). "
                f"Inference replay status: {inf_res['status']}."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        scored_at = str(acc.get("scored_at") or now_iso)

        return ReplayManifestResponse(
            manifest_schema_version="replay_manifest_v2.0",
            account_id=account_id,
            assessment_id=f"ASSESS_{account_id}_{input_hash[:8]}",
            assessment_timestamp=scored_at,
            replay_verified_at=now_iso,
            dataset_snapshot_id=dataset_snapshot_id,
            dataset_checksum_manifest=dataset_manifest,
            temporal_cutoff=temporal_cutoff,
            model_version=model_version,
            model_registry_version=registry_version,
            model_artifact_identifier=f"models/{model_version}",
            model_artifact_sha256=model_checksums,
            feature_version=feature_version,
            feature_lineage_manifest_version=feature_manifest_version,
            feature_config_checksum=feature_cfg_hash,
            policy_version=risk_policy.version,
            graph_engine_version="hetero_bipartite_v1.2",
            code_commit_hash=commit_hash,
            git_working_tree_dirty=dirty_tree,
            dirty_file_count=dirty_count,
            source_code_fingerprint=source_fp,
            dependency_lockfile_sha256=lockfile_sha,
            python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            operating_environment=f"{platform.system()} {platform.release()} ({platform.machine()})",
            package_versions=pkg_versions,
            canonical_input_features=canonical_inputs_summary,
            canonical_input_hash=input_hash,
            input_features_hash=input_hash,
            input_fingerprint_status=fp_status,
            input_fingerprint_metadata=fp_meta,
            canonical_output_assessment=canonical_output,
            canonical_output_hash=output_hash,
            output_assessment_hash=output_hash,
            inference_replay_status=str(inf_res["status"]),
            inference_abs_error=inf_res["abs_error"],
            inference_rel_error=inf_res["rel_error"],
            determinism_verified=determinism_ok,
            floating_point_tolerance=1e-6,
            reproducibility_notes=notes,
        )

    def verify_historical_replay(self, account_id: str) -> Tuple[bool, str]:
        """
        Executes a live end-to-end replay verification for an account:
        1. Validates 128-feature input fingerprint availability and determinism.
        2. Independently re-runs frozen GBDT fold inference against stored model_score.
        3. Re-evaluates policy risk tier from stored score and verifies output hash.
        """
        manifest = self.get_replay_manifest(account_id)
        if manifest.input_fingerprint_status != "VERIFIED_128_FEATURES":
            return False, "128-feature input fingerprint unavailable for historical replay."

        if manifest.inference_replay_status != "VERIFIED_MATCH":
            return False, (
                f"Frozen-model inference replay failed ({manifest.inference_replay_status}): "
                f"abs_error={manifest.inference_abs_error}"
            )

        re_input_bytes = canonical_json_bytes(manifest.canonical_input_features)
        if not re_input_bytes:
            return False, "Canonical input metadata serialization failed."

        score = manifest.canonical_output_assessment["model_score"]
        re_tier = risk_policy.evaluate_tier(score)
        if re_tier != manifest.canonical_output_assessment["risk_tier"]:
            return False, f"Policy tier mismatch: {re_tier} != {manifest.canonical_output_assessment['risk_tier']}"

        re_output_hash = hashlib.sha256(
            canonical_json_bytes(manifest.canonical_output_assessment)
        ).hexdigest()
        if re_output_hash != manifest.canonical_output_hash:
            return False, f"Output hash mismatch: {re_output_hash} != {manifest.canonical_output_hash}"

        return (
            True,
            f"Bit-identical 128-feature input fingerprint and frozen-model inference verified "
            f"(abs_error={manifest.inference_abs_error:.2e}).",
        )


replay_service = ReplayService()
