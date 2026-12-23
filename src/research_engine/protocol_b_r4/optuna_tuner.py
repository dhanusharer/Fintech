"""
src/research_engine/protocol_b_r4/optuna_tuner.py
Strictly Nested Per-Outer-Fold Optuna Hyperparameter Optimization for MULE-X Protocol B (R4).

Invariants:
  1. Optuna sees ONLY `tr_m` inner folds `(itr_s, iva_s)` (`precomputed_inner_splits`); `va_m` NEVER enters Optuna.
  2. Pruning (`MedianPruner`) evaluates exact inner-split PR-AUC (`average_precision_score`), pruning poor trials cleanly.
  3. Final refit for outer `va_m` uses ONLY `tr_m` with `_inner_es_split(y_tr, groups_tr)` and `fixed n_estimators = round(best_iter * 1.1)` (zero outer-fold early stopping).
  4. Full 4-fold inner-OOF arrays (`in_oof_*`) are returned alongside `va_m` predictions using exact winning hyperparameters, guaranteeing leak-free Cleanlab weighting, stacking, calibration, and R2 threshold selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from catboost import CatBoostClassifier
from cleanlab.filter import find_label_issues
import lightgbm as lgb
import numpy as np
import optuna
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb

from src.research_engine.config import RANDOM_SEED
from src.research_engine.nested_v3.base_estimators import _inner_es_split
from src.research_engine.nested_v3.fold_ops import _safe_inner_group_splits

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class InnerFoldSlice:
    split_idx: int
    itr: np.ndarray
    iva: np.ndarray
    X_itr: np.ndarray
    y_itr: np.ndarray
    g_itr: np.ndarray
    X_iva: np.ndarray
    y_iva: np.ndarray


def _lgb_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: np.ndarray,
    params: Dict[str, Any],
    *,
    sample_weight_tr: np.ndarray | None = None,
    max_estimators: int = 360,
    refit: bool = True,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, g_tr, seed=seed)
    p = {
        "objective": "binary",
        "metric": "binary_logloss",
        "max_bin": 63,
        "n_estimators": max_estimators,
        "random_state": seed,
        "n_jobs": n_jobs,
        "verbose": -1,
        **params,
    }
    sw_itr = sample_weight_tr[itr] if sample_weight_tr is not None else None
    probe = lgb.LGBMClassifier(**p)
    probe.fit(
        X_tr[itr],
        y_tr[itr],
        sample_weight=sw_itr,
        eval_set=[(X_tr[iva], y_tr[iva])],
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    best_iter = int(getattr(probe, "best_iteration_", 0) or max_estimators)
    chosen_n = max(45, min(max_estimators, int(round(best_iter * 1.1))))
    if not refit:
        return probe.predict_proba(X_va)[:, 1].astype(np.float64), probe, chosen_n

    final_m = lgb.LGBMClassifier(**{**p, "n_estimators": chosen_n})
    final_m.fit(X_tr, y_tr, sample_weight=sample_weight_tr)
    return final_m.predict_proba(X_va)[:, 1].astype(np.float64), final_m, chosen_n


def _xgb_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: np.ndarray,
    params: Dict[str, Any],
    *,
    max_estimators: int = 450,
    refit: bool = True,
    use_gpu: bool = True,
    n_jobs: int = 12,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, g_tr, seed=seed)
    tm = "gpu_hist" if use_gpu else "hist"
    common = dict(
        tree_method=tm,
        eval_metric="aucpr",
        random_state=seed,
        n_jobs=n_jobs,
        **params,
    )
    try:
        probe = xgb.XGBClassifier(**common, n_estimators=max_estimators, early_stopping_rounds=40)
        probe.fit(X_tr[itr], y_tr[itr], eval_set=[(X_tr[iva], y_tr[iva])], verbose=False)
    except Exception:
        common["tree_method"] = "hist"
        probe = xgb.XGBClassifier(**common, n_estimators=max_estimators, early_stopping_rounds=40)
        probe.fit(X_tr[itr], y_tr[itr], eval_set=[(X_tr[iva], y_tr[iva])], verbose=False)

    best_iter = int(getattr(probe, "best_iteration", max_estimators - 1)) + 1
    chosen_n = max(45, min(max_estimators, int(round(best_iter * 1.1))))
    if not refit:
        return probe.predict_proba(X_va)[:, 1].astype(np.float64), probe, chosen_n
    final_m = xgb.XGBClassifier(**common, n_estimators=chosen_n)
    final_m.fit(X_tr, y_tr, verbose=False)
    return final_m.predict_proba(X_va)[:, 1].astype(np.float64), final_m, chosen_n


def _cb_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    X_va: np.ndarray,
    params: Dict[str, Any],
    *,
    max_iterations: int = 550,
    refit: bool = True,
    use_gpu: bool = True,
    n_jobs: int = 12,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    itr, iva = _inner_es_split(y_tr, g_tr, seed=seed)
    common = dict(
        bootstrap_type="Bernoulli",
        random_seed=seed,
        verbose=0,
        **params,
    )
    if use_gpu:
        common["task_type"] = "GPU"
        common["eval_metric"] = "Logloss"
    else:
        common["task_type"] = "CPU"
        common["thread_count"] = n_jobs
        common["eval_metric"] = "PRAUC"

    try:
        probe = CatBoostClassifier(**common, iterations=max_iterations)
        probe.fit(X_tr[itr], y_tr[itr], eval_set=(X_tr[iva], y_tr[iva]), early_stopping_rounds=45, verbose=False)
    except Exception:
        common["task_type"] = "CPU"
        common["thread_count"] = n_jobs
        common["eval_metric"] = "PRAUC"
        probe = CatBoostClassifier(**common, iterations=max_iterations)
        probe.fit(X_tr[itr], y_tr[itr], eval_set=(X_tr[iva], y_tr[iva]), early_stopping_rounds=45, verbose=False)

    best_iter = int(probe.get_best_iteration() or (max_iterations - 1)) + 1
    chosen_n = max(45, min(max_iterations, int(round(best_iter * 1.1))))
    if not refit:
        return probe.predict_proba(X_va)[:, 1].astype(np.float64), probe, chosen_n
    final_m = CatBoostClassifier(**common, iterations=chosen_n)
    final_m.fit(X_tr, y_tr, verbose=False)
    return final_m.predict_proba(X_va)[:, 1].astype(np.float64), final_m, chosen_n


def _et_fit_predict(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    params: Dict[str, Any],
    *,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, Any, int]:
    m = ExtraTreesClassifier(random_state=seed, n_jobs=n_jobs, **params)
    m.fit(X_tr, y_tr)
    return m.predict_proba(X_va)[:, 1].astype(np.float64), m, int(params.get("n_estimators", 150))


def tune_lgbm_nested(
    outer_fold: int,
    inner_slices: Sequence[InnerFoldSlice],
    X_tr_out: np.ndarray,
    y_tr_out: np.ndarray,
    g_tr_out: np.ndarray,
    X_va_out: np.ndarray,
    *,
    n_trials: int = 16,
    max_estimators: int = 600,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Strictly inner-CV Optuna search for LightGBM inside outer `tr_m`."""
    study_seed = seed + 100 * outer_fold + 1
    sampler = optuna.samplers.TPESampler(seed=study_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, min(4, n_trials // 3)), n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.09, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 100),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.45, 0.85),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.65, 0.95),
            "bagging_freq": trial.suggest_categorical("bagging_freq", [1, 3, 5]),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 25.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 6.0),
        }
        in_oof = np.zeros(len(y_tr_out), dtype=np.float64)
        fold_aps = []
        for s_idx, sl in enumerate(inner_slices):
            pv, _, _ = _lgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, params, max_estimators=max_estimators, refit=False, n_jobs=n_jobs, seed=seed)
            in_oof[sl.iva] = pv
            fold_aps.append(float(average_precision_score(sl.y_iva, pv)))
            trial.report(float(np.mean(fold_aps)), step=s_idx)
            if s_idx < len(inner_slices) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        ap = float(average_precision_score(y_tr_out, in_oof))
        if trial.number % 3 == 0:
            print(f"  [R4 Fold {outer_fold}] LGB trial {trial.number + 1}/{n_trials} ap={ap:.6f}", flush=True)
        return ap

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best_t = study.best_trial
    best_params = dict(best_t.params)
    in_oof_best = np.zeros(len(y_tr_out), dtype=np.float64)
    for sl in inner_slices:
        in_oof_best[sl.iva], _, _ = _lgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, best_params, max_estimators=max_estimators, refit=True, n_jobs=n_jobs, seed=seed)

    va_pred, final_m, chosen_n = _lgb_fit_predict(X_tr_out, y_tr_out, g_tr_out, X_va_out, best_params, max_estimators=max_estimators, refit=True, n_jobs=n_jobs, seed=seed)
    return {
        "va_pred": va_pred,
        "in_oof": in_oof_best,
        "model": final_m,
        "best_iter": chosen_n,
        "best_params": best_params,
        "best_inner_ap": round(float(best_t.value), 6),
        "n_trials_total": len(study.trials),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
    }


def tune_cleanlab_lgbm_nested(
    outer_fold: int,
    inner_slices: Sequence[InnerFoldSlice],
    in_oof_unweighted: np.ndarray,
    X_tr_out: np.ndarray,
    y_tr_out: np.ndarray,
    g_tr_out: np.ndarray,
    X_va_out: np.ndarray,
    *,
    n_trials: int = 12,
    max_estimators: int = 600,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Strictly nested Cleanlab + LGBM tuning inside `tr_m`.
    Precomputes doubly-nested Cleanlab label issues inside each `sl.X_itr` once per outer fold so trials test
    Cleanlab `(neg_noise_weight, pos_noise_weight)` + LGBM regularization without peeking at `va_m` or `sl.iva`!
    """
    # Step 1: precompute strictly `sl.itr`-only Cleanlab flags for each inner split (zero leakage from `sl.iva`)
    inner_cl_flags: Dict[int, np.ndarray] = {}
    for sl in inner_slices:
        sub_splits = _safe_inner_group_splits(sl.y_itr, sl.g_itr, desired_splits=2, seed=seed)
        in2_oof = np.zeros(len(sl.y_itr), dtype=np.float64)
        base_p = {"learning_rate": 0.05, "num_leaves": 95, "min_child_samples": 25, "feature_fraction": 0.7, "scale_pos_weight": 6.0}
        for jtr, jva in sub_splits:
            in2_oof[jva], _, _ = _lgb_fit_predict(sl.X_itr[jtr], sl.y_itr[jtr], sl.g_itr[jtr], sl.X_itr[jva], base_p, max_estimators=220, refit=False, n_jobs=n_jobs, seed=seed)
        inner_cl_flags[sl.split_idx] = find_label_issues(
            labels=sl.y_itr,
            pred_probs=np.column_stack([1.0 - in2_oof, in2_oof]),
            return_indices_ranked_by=None,
            n_jobs=1,
        )

    # Outer tr_m Cleanlab flags strictly from tr_m inner-OOF `in_oof_unweighted`
    outer_cl_flags = find_label_issues(
        labels=y_tr_out,
        pred_probs=np.column_stack([1.0 - in_oof_unweighted, in_oof_unweighted]),
        return_indices_ranked_by=None,
        n_jobs=1,
    )

    study_seed = seed + 100 * outer_fold + 2
    sampler = optuna.samplers.TPESampler(seed=study_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, min(4, n_trials // 3)), n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        neg_w = trial.suggest_float("neg_noise_weight", 0.15, 0.90)
        pos_w = trial.suggest_float("pos_noise_weight", 0.15, 0.95)
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.09, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 15, 90),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.45, 0.85),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.65, 0.95),
            "bagging_freq": trial.suggest_categorical("bagging_freq", [1, 3, 5]),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 12.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 6.0),
        }
        in_oof = np.zeros(len(y_tr_out), dtype=np.float64)
        fold_aps = []
        for s_idx, sl in enumerate(inner_slices):
            fl = inner_cl_flags[sl.split_idx]
            sw = np.ones(len(sl.y_itr), dtype=np.float32)
            sw[fl & (sl.y_itr == 0)] = float(neg_w)
            sw[fl & (sl.y_itr == 1)] = float(pos_w)
            pv, _, _ = _lgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, params, sample_weight_tr=sw, max_estimators=max_estimators, refit=False, n_jobs=n_jobs, seed=seed)
            in_oof[sl.iva] = pv
            fold_aps.append(float(average_precision_score(sl.y_iva, pv)))
            trial.report(float(np.mean(fold_aps)), step=s_idx)
            if s_idx < len(inner_slices) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(average_precision_score(y_tr_out, in_oof))

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best_t = study.best_trial
    bp = dict(best_t.params)
    neg_w = float(bp.pop("neg_noise_weight"))
    pos_w = float(bp.pop("pos_noise_weight"))

    in_oof_best = np.zeros(len(y_tr_out), dtype=np.float64)
    for sl in inner_slices:
        fl = inner_cl_flags[sl.split_idx]
        sw = np.ones(len(sl.y_itr), dtype=np.float32)
        sw[fl & (sl.y_itr == 0)] = neg_w
        sw[fl & (sl.y_itr == 1)] = pos_w
        in_oof_best[sl.iva], _, _ = _lgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, bp, sample_weight_tr=sw, max_estimators=max_estimators, refit=True, n_jobs=n_jobs, seed=seed)

    sw_out = np.ones(len(y_tr_out), dtype=np.float32)
    sw_out[outer_cl_flags & (y_tr_out == 0)] = neg_w
    sw_out[outer_cl_flags & (y_tr_out == 1)] = pos_w
    va_pred, final_m, chosen_n = _lgb_fit_predict(X_tr_out, y_tr_out, g_tr_out, X_va_out, bp, sample_weight_tr=sw_out, max_estimators=max_estimators, refit=True, n_jobs=n_jobs, seed=seed)

    return {
        "va_pred": va_pred,
        "in_oof": in_oof_best,
        "model": final_m,
        "best_iter": chosen_n,
        "best_params": {**bp, "neg_noise_weight": round(neg_w, 4), "pos_noise_weight": round(pos_w, 4)},
        "best_inner_ap": round(float(best_t.value), 6),
        "cleanlab_tr_flagged": int(outer_cl_flags.sum()),
        "cleanlab_tr_pos_flagged": int((outer_cl_flags & (y_tr_out == 1)).sum()),
        "cleanlab_tr_neg_flagged": int((outer_cl_flags & (y_tr_out == 0)).sum()),
        "n_trials_total": len(study.trials),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
    }


def tune_xgb_nested(
    outer_fold: int,
    inner_slices: Sequence[InnerFoldSlice],
    X_tr_out: np.ndarray,
    y_tr_out: np.ndarray,
    g_tr_out: np.ndarray,
    X_va_out: np.ndarray,
    *,
    n_trials: int = 16,
    max_estimators: int = 450,
    use_gpu: bool = True,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Strictly inner-CV Optuna search for XGBoost inside outer `tr_m`."""
    study_seed = seed + 100 * outer_fold + 3
    sampler = optuna.samplers.TPESampler(seed=study_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, min(4, n_trials // 3)), n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 25.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.45, 0.85),
            "gamma": trial.suggest_float("gamma", 0.0, 4.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 25.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 12.0),
        }
        in_oof = np.zeros(len(y_tr_out), dtype=np.float64)
        fold_aps = []
        for s_idx, sl in enumerate(inner_slices):
            pv, _, _ = _xgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, params, max_estimators=max_estimators, refit=False, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)
            in_oof[sl.iva] = pv
            fold_aps.append(float(average_precision_score(sl.y_iva, pv)))
            trial.report(float(np.mean(fold_aps)), step=s_idx)
            if s_idx < len(inner_slices) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(average_precision_score(y_tr_out, in_oof))

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best_t = study.best_trial
    best_params = dict(best_t.params)
    in_oof_best = np.zeros(len(y_tr_out), dtype=np.float64)
    for sl in inner_slices:
        in_oof_best[sl.iva], _, _ = _xgb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, best_params, max_estimators=max_estimators, refit=True, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)

    va_pred, final_m, chosen_n = _xgb_fit_predict(X_tr_out, y_tr_out, g_tr_out, X_va_out, best_params, max_estimators=max_estimators, refit=True, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)
    return {
        "va_pred": va_pred,
        "in_oof": in_oof_best,
        "model": final_m,
        "best_iter": chosen_n,
        "best_params": best_params,
        "best_inner_ap": round(float(best_t.value), 6),
        "n_trials_total": len(study.trials),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
    }


def tune_catboost_nested(
    outer_fold: int,
    inner_slices: Sequence[InnerFoldSlice],
    X_tr_out: np.ndarray,
    y_tr_out: np.ndarray,
    g_tr_out: np.ndarray,
    X_va_out: np.ndarray,
    *,
    n_trials: int = 14,
    max_iterations: int = 600,
    use_gpu: bool = True,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Strictly inner-CV Optuna search for CatBoost inside outer `tr_m`."""
    study_seed = seed + 100 * outer_fold + 4
    sampler = optuna.samplers.TPESampler(seed=study_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, min(4, n_trials // 3)), n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "depth": trial.suggest_int("depth", 5, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 8.0),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 12.0),
        }
        in_oof = np.zeros(len(y_tr_out), dtype=np.float64)
        fold_aps = []
        for s_idx, sl in enumerate(inner_slices):
            pv, _, _ = _cb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, params, max_iterations=max_iterations, refit=False, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)
            in_oof[sl.iva] = pv
            fold_aps.append(float(average_precision_score(sl.y_iva, pv)))
            trial.report(float(np.mean(fold_aps)), step=s_idx)
            if s_idx < len(inner_slices) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(average_precision_score(y_tr_out, in_oof))

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best_t = study.best_trial
    best_params = dict(best_t.params)
    in_oof_best = np.zeros(len(y_tr_out), dtype=np.float64)
    for sl in inner_slices:
        in_oof_best[sl.iva], _, _ = _cb_fit_predict(sl.X_itr, sl.y_itr, sl.g_itr, sl.X_iva, best_params, max_iterations=max_iterations, refit=True, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)

    va_pred, final_m, chosen_n = _cb_fit_predict(X_tr_out, y_tr_out, g_tr_out, X_va_out, best_params, max_iterations=max_iterations, refit=True, use_gpu=use_gpu, n_jobs=n_jobs, seed=seed)
    return {
        "va_pred": va_pred,
        "in_oof": in_oof_best,
        "model": final_m,
        "best_iter": chosen_n,
        "best_params": best_params,
        "best_inner_ap": round(float(best_t.value), 6),
        "n_trials_total": len(study.trials),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
    }


def tune_et_nested(
    outer_fold: int,
    inner_slices: Sequence[InnerFoldSlice],
    X_tr_out: np.ndarray,
    y_tr_out: np.ndarray,
    X_va_out: np.ndarray,
    *,
    n_trials: int = 8,
    n_jobs: int = 8,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """Strictly inner-CV Optuna search for ExtraTrees inside outer `tr_m`."""
    study_seed = seed + 100 * outer_fold + 5
    sampler = optuna.samplers.TPESampler(seed=study_seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=max(3, n_trials // 2), n_warmup_steps=1)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)
    best_cache: Dict[int, np.ndarray] = {}

    def _objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 120, 200, step=40),
            "max_depth": trial.suggest_int("max_depth", 14, 22, step=2),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 12),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.2, 0.35]),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced_subsample", None]),
        }
        in_oof = np.zeros(len(y_tr_out), dtype=np.float64)
        fold_aps = []
        for s_idx, sl in enumerate(inner_slices):
            pv, _, _ = _et_fit_predict(sl.X_itr, sl.y_itr, sl.X_iva, params, n_jobs=n_jobs, seed=seed)
            in_oof[sl.iva] = pv
            fold_aps.append(float(average_precision_score(sl.y_iva, pv)))
            trial.report(float(np.mean(fold_aps)), step=s_idx)
            if s_idx < len(inner_slices) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        best_cache[trial.number] = in_oof
        return float(average_precision_score(y_tr_out, in_oof))

    study.optimize(_objective, n_trials=n_trials, show_progress_bar=False)
    best_t = study.best_trial
    best_params = dict(best_t.params)
    in_oof_best = best_cache.get(best_t.number)
    if in_oof_best is None:
        in_oof_best = np.zeros(len(y_tr_out), dtype=np.float64)
        for sl in inner_slices:
            in_oof_best[sl.iva], _, _ = _et_fit_predict(sl.X_itr, sl.y_itr, sl.X_iva, best_params, n_jobs=n_jobs, seed=seed)

    va_pred, final_m, chosen_n = _et_fit_predict(X_tr_out, y_tr_out, X_va_out, best_params, n_jobs=n_jobs, seed=seed)
    return {
        "va_pred": va_pred,
        "in_oof": in_oof_best,
        "model": final_m,
        "best_iter": chosen_n,
        "best_params": best_params,
        "best_inner_ap": round(float(best_t.value), 6),
        "n_trials_total": len(study.trials),
        "n_trials_pruned": int(sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)),
    }


def tune_simplex_meta_blend(
    outer_fold: int,
    Z_probs_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    Z_probs_va: np.ndarray,
    model_names: Sequence[str],
    *,
    n_trials: int = 80,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Strictly inner 3-fold customer-grouped Optuna optimization over non-negative probability blend weights
    maximizing combined rank + calibration score: `PR-AUC - 0.15 * Brier`, evaluated out-of-sample on `va_m`.
    Zero out-of-fold validation rows touch weight selection.
    """
    pos_g = len(set(g_tr[y_tr == 1]))
    neg_g = len(set(g_tr[y_tr == 0]))
    k = max(2, min(3, pos_g, neg_g))
    sgkf = list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(Z_probs_tr, y_tr, groups=g_tr))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 100 * outer_fold + 6))

    def _obj(trial: optuna.Trial) -> float:
        raw_w = np.array([trial.suggest_float(f"w_{nm}", 0.0, 1.0) for nm in model_names], dtype=np.float64)
        s = float(raw_w.sum())
        w = raw_w / s if s > 1e-9 else np.ones(len(model_names), dtype=np.float64) / len(model_names)
        p_blend = np.clip(Z_probs_tr @ w, 1e-6, 1.0 - 1e-6)
        ap = float(average_precision_score(y_tr, p_blend))
        brier = float(brier_score_loss(y_tr, p_blend))
        return ap - 0.15 * brier

    study.optimize(_obj, n_trials=n_trials, show_progress_bar=False)
    raw_best = np.array([study.best_trial.params[f"w_{nm}"] for nm in model_names], dtype=np.float64)
    w_full = raw_best / float(raw_best.sum()) if float(raw_best.sum()) > 1e-9 else np.ones(len(model_names)) / len(model_names)
    va_blend = np.clip(Z_probs_va @ w_full, 1e-6, 1.0 - 1e-6)

    # Strictly out-of-sample inner OOF predictions for R2 threshold selection (re-fit weights inside each mitr -> miva)
    in_oof_blend = np.zeros(len(y_tr), dtype=np.float64)
    for m_idx, (mitr, miva) in enumerate(sgkf):
        sub_st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 100 * outer_fold + 20 + m_idx))

        def _sub_obj(tr_sub: optuna.Trial) -> float:
            rw = np.array([tr_sub.suggest_float(f"w_{nm}", 0.0, 1.0) for nm in model_names], dtype=np.float64)
            ss = float(rw.sum())
            ww = rw / ss if ss > 1e-9 else np.ones(len(model_names)) / len(model_names)
            pb = np.clip(Z_probs_tr[mitr] @ ww, 1e-6, 1.0 - 1e-6)
            return float(average_precision_score(y_tr[mitr], pb)) - 0.15 * float(brier_score_loss(y_tr[mitr], pb))

        sub_st.optimize(_sub_obj, n_trials=min(45, n_trials), show_progress_bar=False)
        rw_b = np.array([sub_st.best_trial.params[f"w_{nm}"] for nm in model_names], dtype=np.float64)
        ww_b = rw_b / float(rw_b.sum()) if float(rw_b.sum()) > 1e-9 else np.ones(len(model_names)) / len(model_names)
        in_oof_blend[miva] = np.clip(Z_probs_tr[miva] @ ww_b, 1e-6, 1.0 - 1e-6)

    return {
        "va_pred": va_blend,
        "in_oof": in_oof_blend,
        "weights": {nm: round(float(wv), 5) for nm, wv in zip(model_names, w_full)},
    }
