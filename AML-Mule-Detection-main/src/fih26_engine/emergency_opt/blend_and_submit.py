"""
Emergency sprint: evaluate models & blends on H3 OOF (Full + Clean-Neg), compare to Submission #1 OOF,
fold-nested weight selection, write candidate submission(s) + comparison CSV.
Usage: python -m src.fih26_engine.emergency_opt.blend_and_submit [--write NAME]
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

OUTD = Path("output/emergency_optimisation")
REP = Path("reports/emergency_optimisation")
SUB = Path("submissions/emergency_optimisation")
REP.mkdir(parents=True, exist_ok=True)
SUB.mkdir(parents=True, exist_ok=True)
FE = Path("features/fih26/emergency_opt")
SAMPLE = Path("MULE_X_COMPLETE_DATA/CORE/D1_Core_Banking/sample_submission_mule_accounts.csv")


def metrics(y, s):
    n, pos = len(y), int(y.sum())
    o = np.argsort(-s, kind="stable")
    ys = y[o]
    cum = np.cumsum(ys)
    r = {"AP": average_precision_score(y, s), "ROC_AUC": roc_auc_score(y, s)}
    for pct, tag in [(0.005, "0.5%"), (0.01, "1%"), (0.02, "2%")]:
        k = int(round(n * pct))
        r[f"P@{tag}"] = cum[k - 1] / k
        r[f"R@{tag}"] = cum[k - 1] / pos
    k = np.arange(1, n + 1)
    prec, rec = cum / k, cum / pos
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0)
    r["BestF1"] = float(f1.max())
    return r


def rk(x):
    return (rankdata(x) / len(x)).astype(np.float64)


def main(write: str | None, wsel: float | None):
    meta = pd.concat([pd.read_parquet(FE / f"meta_H{h}.parquet") for h in (1, 2, 3)], ignore_index=True)
    h3 = meta["half_block"].values == 3
    m3 = meta.loc[h3, ["account_id", "fold_id", "y_target", "is_pu_uncertain_neg"]].reset_index(drop=True)
    y = m3["y_target"].values.astype(int)
    folds = m3["fold_id"].values
    clean = (y == 1) | (m3["is_pu_uncertain_neg"].values == 0)

    base_oof = pd.read_parquet("output/fih26/d1_track_a_h3_oof_scores.parquet").set_index("account_id")["oof_mule_score"]
    b_oof = base_oof.reindex(m3["account_id"].values).values.astype(np.float64)
    assert not np.isnan(b_oof).any(), "baseline OOF misaligned"
    sub1 = pd.read_csv("submissions/fih26/portal_ready/1_mule_accounts_D1.csv").set_index("account_id")["score"]

    models = {}
    for p in sorted(OUTD.glob("preds_*.npz")):
        z = np.load(p, allow_pickle=True)
        name = p.stem.replace("preds_", "")
        models[name] = dict(oof=z["oof"][h3].astype(np.float64), ev_o=z["ev_o"].astype(np.float64),
                            ev_f=z["ev_f"].astype(np.float64), ev_id=z["ev_account_id"])
    ev_ids = next(iter(models.values()))["ev_id"]
    b_ev = sub1.reindex(ev_ids).values.astype(np.float64)
    assert not np.isnan(b_ev).any()

    cands = {"BASELINE_sub1": (b_oof, b_ev, b_ev)}
    for k, v in models.items():
        cands[k] = (v["oof"], v["ev_o"], v["ev_f"])
    names = list(models)
    if len(names) > 1:
        cands["NEW_prob_mean"] = tuple(np.mean([cands[k][i] for k in names], axis=0) for i in range(3))
        cands["NEW_rank_mean"] = tuple(np.mean([rk(cands[k][i]) for k in names], axis=0) for i in range(3))
    new_key = "NEW_prob_mean" if len(names) > 1 else names[0]
    no, eo, ef = cands[new_key]
    for w in (0.3, 0.5, 0.7, 0.85):
        cands[f"BLEND_rank_new{w}"] = (w * rk(no) + (1 - w) * rk(b_oof), w * rk(eo) + (1 - w) * rk(b_ev), w * rk(ef) + (1 - w) * rk(b_ev))
        cands[f"BLEND_prob_new{w}"] = (w * no + (1 - w) * b_oof, w * eo + (1 - w) * b_ev, w * ef + (1 - w) * b_ev)

    rows = []
    for k, (o, _, _) in cands.items():
        r = {"candidate": k}
        r.update({f"{m}": round(v, 5) for m, v in metrics(y, o).items()})
        r.update({f"clean_{m}": round(v, 5) for m, v in metrics(y[clean], o[clean]).items() if m in ("AP", "P@1%", "R@1%", "BestF1")})
        r["fold_AP_std"] = round(float(np.std([average_precision_score(y[folds == f], o[folds == f]) for f in range(5)])), 5)
        r["folds_beating_baseline"] = int(sum(average_precision_score(y[folds == f], o[folds == f]) >
                                              average_precision_score(y[folds == f], b_oof[folds == f]) for f in range(5)))
        rows.append(r)
    res = pd.DataFrame(rows).sort_values("AP", ascending=False)

    # fold-nested selection of prob-blend weight (honest estimate of the selection procedure)
    grid = np.linspace(0, 1, 21)
    nested = np.zeros(len(y))
    chosen = []
    for f in range(5):
        tr = folds != f
        best = max(grid, key=lambda w: average_precision_score(y[tr], w * no[tr] + (1 - w) * b_oof[tr]))
        chosen.append(float(best))
        nested[folds == f] = best * no[folds == f] + (1 - best) * b_oof[folds == f]
    nr = metrics(y, nested)
    print(f"[nested prob-blend] weights per fold={chosen} -> AP={nr['AP']:.5f} P@1%={nr['P@1%']:.5f} R@1%={nr['R@1%']:.5f}")
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    res.to_csv(REP / "model_comparison.csv", index=False)
    json.dump({"nested_prob_blend_weights": chosen, "nested_prob_blend_metrics": nr, "new_key": new_key},
              open(REP / "nested_selection.json", "w"), indent=1, default=float)

    if write:
        key, variant = write.split(":") if ":" in write else (write, "f")
        if key == "NESTED":
            w = float(np.mean(chosen)) if wsel is None else wsel
            sc = w * (ef if variant == "f" else eo) + (1 - w) * b_ev
            tag = f"nestedprob_w{w:.2f}_{variant}"
        else:
            sc = cands[key][2 if variant == "f" else 1]
            tag = f"{key}_{variant}"
        smp = pd.read_csv(SAMPLE, usecols=["account_id"])
        s = pd.Series(sc, index=ev_ids).reindex(smp["account_id"].values)
        assert s.notna().all() and np.isfinite(s.values).all()
        lo, hi = s.min(), s.max()
        if lo < 0 or hi > 1:
            s = (s - lo) / (hi - lo)
        s = s.clip(1e-7, 1.0)
        out = SUB / "1_mule_accounts_D1_improved.csv.gz"
        txt = "account_id,score\n" + "\n".join(f"{a},{v:.7f}" for a, v in zip(smp["account_id"].values, s.values)) + "\n"
        with gzip.open(out, "wt", encoding="utf-8", newline="\n") as fh:
            fh.write(txt)
        # read-back validation
        rb = pd.read_csv(out, dtype={"account_id": str})
        ok = (list(rb.columns) == ["account_id", "score"] and len(rb) == len(smp)
              and (rb["account_id"].values == smp["account_id"].values).all()
              and rb["account_id"].is_unique and np.isfinite(rb["score"].values).all() and rb["score"].nunique() > 1000)
        sha = hashlib.sha256(out.read_bytes()).hexdigest()
        top = rb["score"].values >= np.quantile(rb["score"].values, 0.99)
        info = {"file": str(out), "source": tag, "rows": int(len(rb)), "valid": bool(ok), "sha256": sha,
                "unique_scores": int(rb["score"].nunique()), "min": float(rb["score"].min()), "max": float(rb["score"].max()),
                "overlap_top1pct_with_sub1": float(np.mean(top & (sub1.reindex(rb["account_id"]).values >= np.quantile(sub1.values, 0.99))) / 0.01)}
        json.dump(info, open(REP / "submission_validation.json", "w"), indent=1)
        print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default=None)
    ap.add_argument("--w", type=float, default=None)
    a = ap.parse_args()
    main(a.write, a.w)
