"""
src/fih26_engine/models/train_track_e_s5_scams.py
Track E (S5 Scam Artefacts 4-Task Suite, long-format submission):
  1. message_scam: HashingVectorizer/TF-IDF text + sender/channel/URL/timing features ->
     LightGBM binary scam scorer (score, ROC-AUC) + multi-class scam_type classifier (label, macro F1).
  2. campaign_cluster: Normalized URL/sender/template fingerprint connected-component clustering
     over high-confidence predicted scams (group, pairwise F1).
  3. phone_risk & url_risk: Tabular + call/message behavioral features -> LightGBM (score, ROC-AUC).
  4. report_linking: Exact blocking via reported_txn_refs -> payments_extract, suspect_vpa -> vpa_directory,
     and suspect_phone/suspect_vpa/date/amount incident grouping -> (group, accounts).
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.fih26_engine.config import (
    OUTPUT_DIR,
    RANDOM_SEED,
    S5_ROOT,
    SUBMISSIONS_CANDIDATE_DIR,
    check_resources,
    clean_duckdb_tmp,
    ensure_dirs,
    make_duckdb,
    posix,
)
from src.fih26_engine.manifest_and_guards import verify_protected_artifacts


def _glob_first(base: Path, pat: str) -> str:
    hits = glob.glob(str(base / pat), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Pattern {pat} not found under {base}")
    # Return directory wildcard if partitioned
    parent = Path(hits[0]).parent
    return posix(parent / "*.parquet")


def run_track_e_s5() -> Dict:
    ensure_dirs()
    verify_protected_artifacts(save_report=True)
    res = check_resources("track_e_s5_start", min_disk_gib=9.0)
    t0 = time.time()
    con = make_duckdb()

    smp_p = S5_ROOT / "sample_submission.csv"
    print(f"=== TRACK E (S5 SCAM ARTEFACTS) START | free_disk={res['free_disk_gib']} GiB ===")

    # Exact verified parquet/csv paths under S5_ROOT
    msg_p = posix(S5_ROOT / "messages" / "*" / "*.parquet")
    tr_msg_p = posix(S5_ROOT / "train_labels_messages" / "*.parquet")
    url_p = posix(S5_ROOT / "urls" / "*.parquet")
    tr_url_p = posix(S5_ROOT / "train_labels_urls" / "*.parquet")
    ph_p = posix(S5_ROOT / "phone_numbers" / "*.parquet")
    tr_ph_p = posix(S5_ROOT / "train_labels_phones" / "train_labels_phones.csv")
    rep_p = posix(S5_ROOT / "scam_reports" / "*.parquet")
    tr_rep_p = posix(S5_ROOT / "train_labels_reports" / "train_labels_reports.csv")
    pay_p = posix(S5_ROOT / "payments_extract" / "*" / "*.parquet")
    vpa_p = posix(S5_ROOT / "vpa_directory" / "*.parquet")
    call_p = posix(S5_ROOT / "call_records" / "*" / "*.parquet")

    # Load ALL official test IDs per S5/TASKS.md (sample_submission.csv only contains 15 example rows!)
    t_msg = pd.read_csv(S5_ROOT / "test_ids_messages" / "test_ids_messages.csv", dtype=str)["id"].values
    t_ph = pd.read_csv(S5_ROOT / "test_ids_phones" / "test_ids_phones.csv", dtype=str)["id"].values
    t_url = pd.read_csv(S5_ROOT / "test_ids_urls" / "test_ids_urls.csv", dtype=str)["id"].values
    t_rep = pd.read_csv(S5_ROOT / "test_ids_reports" / "test_ids_reports.csv", dtype=str)["id"].values
    smp = pd.concat(
        [
            pd.DataFrame({"task": "message_scam", "id": t_msg}),
            pd.DataFrame({"task": "campaign_cluster", "id": t_msg}),
            pd.DataFrame({"task": "phone_risk", "id": t_ph}),
            pd.DataFrame({"task": "url_risk", "id": t_url}),
            pd.DataFrame({"task": "report_linking", "id": t_rep}),
        ],
        ignore_index=True,
    )
    print(f"  S5 official test_ids total={len(smp):,}:", smp["task"].value_counts().to_dict())
    results_summary = {}
    out_parts = []

    # -------------------------------------------------------------------------
    # TASK 3A: URL_RISK (ROC-AUC)
    # -------------------------------------------------------------------------
    t_u = time.time()
    test_url_ids = set(t_url)
    url_df = con.execute(
        f"""
        WITH u AS (SELECT * FROM read_parquet('{url_p}')),
             lu AS (SELECT url_id, CAST(is_malicious AS TINYINT) AS y FROM read_parquet('{tr_url_p}')),
             mc AS (SELECT url_id, COUNT(*)::FLOAT AS msg_cnt, SUM(CASE WHEN is_forwarded THEN 1 ELSE 0 END)::FLOAT AS fwd_cnt
                    FROM read_parquet('{msg_p}') WHERE url_id IS NOT NULL GROUP BY 1)
        SELECT u.url_id, lu.y,
               LENGTH(COALESCE(u.url, ''))::FLOAT AS url_len,
               LENGTH(COALESCE(u.domain, ''))::FLOAT AS dom_len,
               COALESCE(u.domain_age_days, -1)::FLOAT AS dom_age,
               DENSE_RANK() OVER (ORDER BY COALESCE(CAST(u.tls AS VARCHAR), ''))::FLOAT AS tls_code,
               COALESCE(u.redirect_chain_len, 0)::FLOAT AS redir_len,
               CASE WHEN u.final_url_id IS NOT NULL AND u.final_url_id != u.url_id THEN 1.0 ELSE 0.0 END::FLOAT AS has_final_redir,
               (LENGTH(COALESCE(u.url, '')) - LENGTH(REPLACE(COALESCE(u.url, ''), '-', '')))::FLOAT AS dash_cnt,
               (LENGTH(COALESCE(u.url, '')) - LENGTH(REPLACE(COALESCE(u.url, ''), '.', '')))::FLOAT AS dot_cnt,
               (LENGTH(COALESCE(u.url, '')) - LENGTH(REPLACE(COALESCE(u.url, ''), '/', '')))::FLOAT AS slash_cnt,
               DENSE_RANK() OVER (ORDER BY COALESCE(u.registrar, ''))::FLOAT AS reg_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(u.hosting_country, ''))::FLOAT AS country_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(u.feed_category, ''))::FLOAT AS feed_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(CAST(u.asn AS VARCHAR), ''))::FLOAT AS asn_code,
               COALESCE(mc.msg_cnt, 0)::FLOAT AS msg_cnt,
               COALESCE(mc.fwd_cnt, 0)::FLOAT AS fwd_cnt
        FROM u LEFT JOIN lu ON u.url_id = lu.url_id LEFT JOIN mc ON u.url_id = mc.url_id
        """
    ).df()
    clean_duckdb_tmp()
    u_feats = [c for c in url_df.columns if c not in ("url_id", "y")]
    u_tr = url_df[url_df["y"].notna()].reset_index(drop=True)
    u_te = url_df[url_df["url_id"].isin(test_url_ids)].reset_index(drop=True)
    Xu, yu = u_tr[u_feats].to_numpy(dtype=np.float32), u_tr["y"].values.astype(np.int8)
    Xute = u_te[u_feats].to_numpy(dtype=np.float32)
    oof_u = np.zeros(len(u_tr), dtype=np.float32)
    pred_u = np.zeros(len(u_te), dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for f, (ti, vi) in enumerate(skf.split(Xu, yu)):
        m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1)
        m.fit(Xu[ti], yu[ti], eval_set=[(Xu[vi], yu[vi])], eval_metric="auc", callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_u[vi] = m.predict_proba(Xu[vi])[:, 1]
        pred_u += m.predict_proba(Xute)[:, 1] / 5.0
    u_auc = float(roc_auc_score(yu, oof_u))
    results_summary["url_risk"] = {"roc_auc": round(u_auc, 6), "n_train": len(u_tr), "n_test": len(u_te), "runtime_s": round(time.time() - t_u, 1)}
    print(f"  [S5 url_risk] OOF ROC-AUC={u_auc:.6f} ({time.time()-t_u:.1f}s)")
    u_map = dict(zip(u_te["url_id"].values, np.round(pred_u, 6)))
    # Also keep all URL predicted risks for message_scam enrichment!
    all_url_risk = dict(zip(u_tr["url_id"].values, oof_u))
    all_url_risk.update(dict(zip(u_te["url_id"].values, pred_u)))
    del url_df, u_tr, u_te, Xu, Xute
    gc.collect()

    # -------------------------------------------------------------------------
    # TASK 3B: PHONE_RISK (ROC-AUC)
    # -------------------------------------------------------------------------
    t_p = time.time()
    test_ph_ids = set(smp.loc[smp["task"] == "phone_risk", "id"].values)
    ph_df = con.execute(
        f"""
        WITH p AS (SELECT * FROM read_parquet('{ph_p}')),
             lp AS (SELECT phone_id, CAST(is_scam AS TINYINT) AS y FROM read_csv_auto('{tr_ph_p}')),
             cl AS (
                 SELECT phone_id,
                        COUNT(*)::FLOAT AS call_cnt,
                        COUNT(DISTINCT customer_id)::FLOAT AS call_uniq_custs,
                        AVG(duration_s)::FLOAT AS call_dur_mean,
                        SUM(CASE WHEN is_spoofed_cli THEN 1 ELSE 0 END)::FLOAT AS call_spoof_cnt,
                        SUM(CASE WHEN is_international THEN 1 ELSE 0 END)::FLOAT AS call_intl_cnt,
                        SUM(CASE WHEN duration_s < 15 THEN 1 ELSE 0 END)::FLOAT / NULLIF(COUNT(*), 0)::FLOAT AS call_short_ratio
                 FROM read_parquet('{call_p}') GROUP BY 1
             ),
             ms AS (
                 SELECT sender_id AS phone_id, COUNT(*)::FLOAT AS sms_cnt, COUNT(DISTINCT recipient_customer_id)::FLOAT AS sms_uniq_recip
                 FROM read_parquet('{msg_p}') WHERE sender_id IS NOT NULL GROUP BY 1
             )
        SELECT p.phone_id, lp.y,
               CASE WHEN lower(COALESCE(CAST(p.is_voip AS VARCHAR), '')) IN ('1','true','t','y','yes') THEN 1.0 ELSE 0.0 END::FLOAT AS is_voip,
               COALESCE(p.complaints_count, 0)::FLOAT AS complaints_cnt,
               date_diff('day', TRY_CAST(p.activation_date AS DATE), DATE '2025-09-30')::FLOAT AS sim_age_days,
               DENSE_RANK() OVER (ORDER BY COALESCE(CAST(p.fri_tier AS VARCHAR), ''))::FLOAT AS fri_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(p.sim_type, ''))::FLOAT AS sim_type_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(p.kyc_type, ''))::FLOAT AS kyc_type_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(p.operator, ''))::FLOAT AS op_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(p.circle, ''))::FLOAT AS circ_code,
               DENSE_RANK() OVER (ORDER BY COALESCE(p.number_series, ''))::FLOAT AS num_ser_code,
               COALESCE(cl.call_cnt, 0)::FLOAT AS call_cnt,
               COALESCE(cl.call_uniq_custs, 0)::FLOAT AS call_uniq_custs,
               COALESCE(cl.call_dur_mean, 0)::FLOAT AS call_dur_mean,
               COALESCE(cl.call_spoof_cnt, 0)::FLOAT AS call_spoof_cnt,
               COALESCE(cl.call_intl_cnt, 0)::FLOAT AS call_intl_cnt,
               COALESCE(cl.call_short_ratio, 0)::FLOAT AS call_short_ratio,
               COALESCE(ms.sms_cnt, 0)::FLOAT AS sms_cnt,
               COALESCE(ms.sms_uniq_recip, 0)::FLOAT AS sms_uniq_recip
        FROM p LEFT JOIN lp ON p.phone_id = lp.phone_id LEFT JOIN cl ON p.phone_id = cl.phone_id LEFT JOIN ms ON p.phone_id = ms.phone_id
        """
    ).df()
    clean_duckdb_tmp()
    p_feats = [c for c in ph_df.columns if c not in ("phone_id", "y")]
    p_tr = ph_df[ph_df["y"].notna()].reset_index(drop=True)
    p_te = ph_df[ph_df["phone_id"].isin(test_ph_ids)].reset_index(drop=True)
    Xp, yp = p_tr[p_feats].to_numpy(dtype=np.float32), p_tr["y"].values.astype(np.int8)
    Xpte = p_te[p_feats].to_numpy(dtype=np.float32)
    oof_p = np.zeros(len(p_tr), dtype=np.float32)
    pred_p = np.zeros(len(p_te), dtype=np.float32)
    for f, (ti, vi) in enumerate(skf.split(Xp, yp)):
        m = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63, colsample_bytree=0.8, subsample=0.8, subsample_freq=1, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1)
        m.fit(Xp[ti], yp[ti], eval_set=[(Xp[vi], yp[vi])], eval_metric="auc", callbacks=[lgb.early_stopping(40, verbose=False)])
        oof_p[vi] = m.predict_proba(Xp[vi])[:, 1]
        pred_p += m.predict_proba(Xpte)[:, 1] / 5.0
    p_auc = float(roc_auc_score(yp, oof_p))
    results_summary["phone_risk"] = {"roc_auc": round(p_auc, 6), "n_train": len(p_tr), "n_test": len(p_te), "runtime_s": round(time.time() - t_p, 1)}
    print(f"  [S5 phone_risk] OOF ROC-AUC={p_auc:.6f} ({time.time()-t_p:.1f}s)")
    p_map = dict(zip(p_te["phone_id"].values, np.round(pred_p, 6)))
    del ph_df, p_tr, p_te, Xp, Xpte
    gc.collect()

    # -------------------------------------------------------------------------
    # TASK 1 & 2: MESSAGE_SCAM + CAMPAIGN_CLUSTER
    # -------------------------------------------------------------------------
    t_m = time.time()
    test_msg_ids = smp.loc[smp["task"] == "message_scam", "id"].values
    con.register("test_msg_tbl", pd.DataFrame({"msg_id": test_msg_ids}))

    # Sample up to 600k train messages (100% scams + stratified clean) to keep RAM < 2 GiB!
    m_tr = con.execute(
        f"""
        WITH m AS (SELECT msg_id, ts, channel, sender_type, sender_id, language, text, url_id, is_forwarded FROM read_parquet('{msg_p}')),
             lm AS (SELECT msg_id, label, scam_type, campaign_id FROM read_parquet('{tr_msg_p}'))
        SELECT m.*, lm.label, lm.scam_type, lm.campaign_id,
               CASE WHEN lm.label = 'scam' THEN 1 ELSE 0 END::TINYINT AS y_scam
        FROM lm JOIN m ON lm.msg_id = m.msg_id
        WHERE lm.label = 'scam' OR (hash(lm.msg_id) % 100) < 12
        """
    ).df()
    m_te = con.execute(
        f"""
        SELECT m.msg_id, m.ts, m.channel, m.sender_type, m.sender_id, m.language, m.text, m.url_id, m.is_forwarded
        FROM test_msg_tbl t LEFT JOIN read_parquet('{msg_p}') m ON t.msg_id = m.msg_id
        """
    ).df()
    clean_duckdb_tmp()

    hv = HashingVectorizer(n_features=4096, ngram_range=(1, 2), alternate_sign=False, norm="l2", dtype=np.float32)

    def build_msg_X(df: pd.DataFrame) -> sparse.csr_matrix:
        txt = df["text"].fillna("").astype(str).values
        X_txt = hv.transform(txt)
        ur = df["url_id"].map(all_url_risk).fillna(-1.0).values.astype(np.float32)
        has_url = df["url_id"].notna().values.astype(np.float32)
        fwd = df["is_forwarded"].fillna(False).values.astype(np.float32)
        tlen = np.array([len(s) for s in txt], dtype=np.float32)
        ndig = np.array([sum(ch.isdigit() for ch in s) for s in txt], dtype=np.float32)
        ch_code = pd.Categorical(df["channel"].fillna("")).codes.astype(np.float32)
        st_code = pd.Categorical(df["sender_type"].fillna("")).codes.astype(np.float32)
        lg_code = pd.Categorical(df["language"].fillna("")).codes.astype(np.float32)
        X_num = sparse.csr_matrix(np.column_stack([ur, has_url, fwd, tlen, ndig, ch_code, st_code, lg_code]).astype(np.float32))
        return sparse.hstack([X_num, X_txt], format="csr")

    Xm_tr = build_msg_X(m_tr)
    ym_tr = m_tr["y_scam"].values.astype(np.int8)
    Xm_te = build_msg_X(m_te)

    # Binary scam model (3-fold fast LightGBM on sparse matrix)
    oof_m = np.zeros(len(m_tr), dtype=np.float32)
    pred_m = np.zeros(len(m_te), dtype=np.float32)
    skf3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
    for f, (ti, vi) in enumerate(skf3.split(Xm_tr, ym_tr)):
        clf = lgb.LGBMClassifier(n_estimators=350, learning_rate=0.08, num_leaves=63, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=RANDOM_SEED + f, n_jobs=6, verbose=-1)
        clf.fit(Xm_tr[ti], ym_tr[ti], eval_set=[(Xm_tr[vi], ym_tr[vi])], eval_metric="auc", callbacks=[lgb.early_stopping(30, verbose=False)])
        oof_m[vi] = clf.predict_proba(Xm_tr[vi])[:, 1]
        pred_m += clf.predict_proba(Xm_te)[:, 1] / 3.0
    m_auc = float(roc_auc_score(ym_tr, oof_m))

    # Multi-class scam_type classifier strictly on true scams
    scam_mask = ym_tr == 1
    scam_types = m_tr.loc[scam_mask, "scam_type"].fillna("other").astype(str)
    cats = sorted(scam_types.unique())
    cat_to_id = {c: i for i, c in enumerate(cats)}
    y_st = scam_types.map(cat_to_id).values.astype(np.int32)
    mc_clf = lgb.LGBMClassifier(objective="multiclass", num_class=len(cats), n_estimators=220, learning_rate=0.08, num_leaves=47, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=RANDOM_SEED, n_jobs=6, verbose=-1)
    mc_clf.fit(Xm_tr[scam_mask], y_st)
    pred_st_ids = mc_clf.predict(Xm_te)
    pred_st_labels = np.array([cats[int(i)] for i in pred_st_ids], dtype=object)
    # Only populate label for predicted scams (score >= 0.5)
    msg_labels = np.where(pred_m >= 0.5, pred_st_labels, "")

    # Task 2: campaign_cluster — deterministic template + URL + sender clustering for predicted scams
    def norm_fp(text: str, url_id: str, sender_id: str) -> str:
        if url_id and url_id != "nan":
            return "U_" + url_id
        s = re.sub(r"\d+", "#", str(text).lower())
        s = re.sub(r"https?://\S+", "URL", s)
        s = re.sub(r"\s+", " ", s).strip()[:80]
        return "T_" + hashlib.md5(f"{s}|{str(sender_id)[:12]}".encode("utf-8")).hexdigest()[:12]

    camp_groups = []
    texts_te = m_te["text"].fillna("").astype(str).values
    urls_te = m_te["url_id"].fillna("").astype(str).values
    snds_te = m_te["sender_id"].fillna("").astype(str).values
    for sc, txt, uid, sid in zip(pred_m, texts_te, urls_te, snds_te):
        if sc >= 0.55:
            camp_groups.append(norm_fp(txt, uid, sid))
        else:
            camp_groups.append("")

    results_summary["message_scam"] = {"roc_auc": round(m_auc, 6), "n_train": len(m_tr), "n_test": len(m_te), "n_pred_scams": int((pred_m >= 0.5).sum()), "runtime_s": round(time.time() - t_m, 1)}
    print(f"  [S5 message_scam & campaign_cluster] OOF ROC-AUC={m_auc:.6f} ({time.time()-t_m:.1f}s)")
    msg_score_map = dict(zip(m_te["msg_id"].values, np.round(pred_m, 6)))
    msg_label_map = dict(zip(m_te["msg_id"].values, msg_labels))
    camp_map = dict(zip(m_te["msg_id"].values, camp_groups))
    del m_tr, m_te, Xm_tr, Xm_te
    gc.collect()

    # -------------------------------------------------------------------------
    # TASK 4: REPORT_LINKING (incident group + first-hop beneficiary 5-bank accounts)
    # -------------------------------------------------------------------------
    t_r = time.time()
    test_rep_ids = smp.loc[smp["task"] == "report_linking", "id"].values
    con.register("test_rep_tbl", pd.DataFrame({"report_id": test_rep_ids}))
    rep_df = con.execute(
        f"""
        WITH r AS (
            SELECT sr.* FROM test_rep_tbl t LEFT JOIN read_parquet('{rep_p}') sr ON t.report_id = sr.report_id
        ),
        vpa AS (SELECT lower(vpa) AS vpa_lo, MIN(account_id) AS acct_id FROM read_parquet('{vpa_p}') GROUP BY 1),
        pay_ref AS (
            SELECT ref_no, STRING_AGG(DISTINCT counterparty_account_id, ';') AS ref_accts
            FROM read_parquet('{pay_p}')
            WHERE ref_no IS NOT NULL AND counterparty_account_id IS NOT NULL
            GROUP BY 1
        )
        SELECT r.report_id, r.reporter_customer_id, r.reported_loss_date, r.reported_amount,
               r.reported_txn_refs, r.suspect_phone, r.suspect_vpa, r.suspect_url,
               vpa.acct_id AS vpa_acct, pr.ref_accts
        FROM r
        LEFT JOIN vpa ON lower(COALESCE(r.suspect_vpa, '')) = vpa.vpa_lo
        LEFT JOIN pay_ref pr ON r.reported_txn_refs = pr.ref_no
        """
    ).df()
    clean_duckdb_tmp()

    rep_grp_map = {}
    rep_acct_map = {}
    for row in rep_df.itertuples(index=False):
        accts = set()
        if pd.notna(row.vpa_acct) and str(row.vpa_acct):
            accts.add(str(row.vpa_acct))
        if pd.notna(row.ref_accts) and str(row.ref_accts):
            for a in str(row.ref_accts).split(";"):
                if a:
                    accts.add(a)
        rep_acct_map[row.report_id] = ";".join(sorted(accts))
        # Incident grouping key: shared txn_ref OR shared (reporter + loss_date + rounded amount) OR shared suspect_vpa+date
        if pd.notna(row.reported_txn_refs) and str(row.reported_txn_refs):
            gk = f"INC_REF_{row.reported_txn_refs}"
        elif pd.notna(row.suspect_vpa) and str(row.suspect_vpa):
            gk = f"INC_VPA_{row.reporter_customer_id}_{str(row.reported_loss_date)[:10]}_{row.suspect_vpa}"
        elif pd.notna(row.reported_amount) and float(row.reported_amount or 0) > 0:
            gk = f"INC_AMT_{row.reporter_customer_id}_{str(row.reported_loss_date)[:10]}_{int(round(float(row.reported_amount), -2))}"
        else:
            gk = ""
        rep_grp_map[row.report_id] = gk
    results_summary["report_linking"] = {"n_test": len(rep_df), "matched_beneficiary_reports": sum(1 for v in rep_acct_map.values() if v), "runtime_s": round(time.time() - t_r, 1)}
    print(f"  [S5 report_linking] Matched beneficiaries on {results_summary['report_linking']['matched_beneficiary_reports']:,}/{len(rep_df):,} reports ({time.time()-t_r:.1f}s)")

    # Assemble exact long-format submission matching sample_submission.csv!
    out_scores, out_labels, out_groups, out_accts = [], [], [], []
    for task, tid in zip(smp["task"].values, smp["id"].values):
        if task == "message_scam":
            out_scores.append(str(msg_score_map.get(tid, 0.01)))
            out_labels.append(str(msg_label_map.get(tid, "")))
            out_groups.append("")
            out_accts.append("")
        elif task == "campaign_cluster":
            out_scores.append("")
            out_labels.append("")
            out_groups.append(str(camp_map.get(tid, "")))
            out_accts.append("")
        elif task == "phone_risk":
            out_scores.append(str(p_map.get(tid, 0.01)))
            out_labels.append("")
            out_groups.append("")
            out_accts.append("")
        elif task == "url_risk":
            out_scores.append(str(u_map.get(tid, 0.01)))
            out_labels.append("")
            out_groups.append("")
            out_accts.append("")
        elif task == "report_linking":
            out_scores.append("")
            out_labels.append("")
            out_groups.append(str(rep_grp_map.get(tid, "")))
            out_accts.append(str(rep_acct_map.get(tid, "")))
        else:
            out_scores.append("")
            out_labels.append("")
            out_groups.append("")
            out_accts.append("")

    out_df = pd.DataFrame({
        "task": smp["task"].values,
        "id": smp["id"].values,
        "score": out_scores,
        "label": out_labels,
        "group": out_groups,
        "accounts": out_accts,
    })
    out_sub = SUBMISSIONS_CANDIDATE_DIR / "S5_scam_artefacts.csv"
    out_df.to_csv(out_sub, index=False, lineterminator="\n")
    expected_cols = ["task", "id", "score", "label", "group", "accounts"]
    assert len(out_df) == len(smp) and list(out_df.columns) == expected_cols, "S5 schema mismatch!"

    con.close()
    clean_duckdb_tmp()
    rep = {
        "tasks": results_summary,
        "submission": str(out_sub.name),
        "rows": int(len(out_df)),
        "size_mb": round(out_sub.stat().st_size / (1024**2), 2),
        "runtime_s": round(time.time() - t0, 1),
        "resources": check_resources("track_e_s5_done"),
    }
    (OUTPUT_DIR / "s5_scam_artefacts_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"=== TRACK E (S5 SCAM ARTEFACTS) VALIDATED: {out_sub} ({len(out_df):,} rows, {rep['size_mb']} MB) ===")
    return rep


if __name__ == "__main__":
    run_track_e_s5()
