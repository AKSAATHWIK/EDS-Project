"""Experiment: learn to match the same product across recall registers (US CPSC vs Health Canada).

Task       Given a US recall and a Canadian recall, decide whether they are the same product recall.
Labels     "Labels in the wild": US recalls that link to their Canadian notice (declared joint recalls).
           For a linked US recall, its linked Canadian notice(s) are positives and every other
           candidate is a negative.
Blocking   Each US recall gets its top-K Canadian candidates by cheap similarity within +-730 days,
           plus any Canadian recall sharing a barcode or a rare model number.
Split      Time-based: train on US recalls before 2023, test on 2023 onwards.
Baselines  majority class, exact barcode, title-similarity threshold, top-1 by blocking score.
Models     logistic regression, random forest, gradient boosting.
Ablations  drop each feature group, and add the date gap (expected to leak: joint recalls are same-day).
Apply      best model -> US recalls NOT declared joint -> predicted matches -> recall-lag analysis,
           plus a stratified sample for hand annotation.

Usage:
  python -I src/experiment_matching.py <us_json> <ca_bulk_json> <ca_pages_jsonl> <old_link_map_json> <out_dir>
"""
# %% exp-setup
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match_us_ca import answer_key_pairs, load_ca, load_us, SINCE  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_fscore_support  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

K = 10
WINDOW = 730
SPLIT_DATE = "2023-01-01"
SEED = 13

HAZARD_WORDS = ["fire", "burn", "chok", "strangulat", "entrap", "fall", "lacerat", "electr", "shock", "lead",
                "chemical", "ingest", "magnet", "battery", "suffocat", "drown", "tip", "crush", "poison",
                "carbon monoxide", "flammab", "injur", "explo", "overheat", "cut", "pinch", "asphyx"]

FEATURE_GROUPS = {
    "title": ["title_set", "title_sort", "title_partial", "title_rank"],
    "company": ["company"],
    "description": ["desc_cos", "desc_rank"],
    "model_number": ["model_shared", "model_jacc"],
    "barcode": ["barcode"],
    "hazard_origin": ["hazard_jacc", "origin_match"],
}
DATE_FEATURES = ["abs_days"]
ABLATION_MODEL = "random_forest"


def hazard_set(text):
    t = (text or "").lower()
    return {w for w in HAZARD_WORDS if w in t}


def origin_match(us_origin, ca_origin):
    us_c = [c.strip().lower() for c in (us_origin or "").split(";") if c.strip()]
    ca_o = (ca_origin or "").lower()
    if not us_c or not ca_o:
        return 0.5
    aliases = {"united states": ["usa", "united states", "u.s."], "china": ["china"], "taiwan": ["taiwan"]}
    for c in us_c:
        for a in aliases.get(c, [c]):
            if a in ca_o:
                return 1.0
    return 0.0


# %% candidates
def build_candidates(us, ca, chunk=600):
    """Blocking + pair features. `us` is the left register (us_* columns), `ca` the right one (ca_* columns).
    Similarity matrices are computed in chunks of left-register rows so large registers fit in memory."""
    us = us.reset_index(drop=True)
    ca = ca.reset_index(drop=True)
    us_str_all = (us.us_company + " " + us.us_product).str.lower().tolist()
    ca_str = (ca.ca_brands + " " + ca.ca_product).str.lower().tolist()
    ca_comp_str = (ca.ca_brands + " " + ca.ca_companies + " " + ca.ca_title).str.lower().tolist()
    us_comp_all = us.us_company.str.lower().tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
    vec.fit(pd.concat([us.us_desc, ca.ca_affected]))
    ca_tfidf = vec.transform(ca.ca_affected)
    cad = pd.to_datetime(ca.ca_date).values

    # forced candidates: shared barcode or rare model token
    upc_to_ca, tok_to_ca = {}, {}
    from collections import Counter
    df_ca = Counter(t for s in ca.ca_models for t in s)
    df_us = Counter(t for s in us.us_models for t in s)
    for j, s in enumerate(ca.ca_upcs):
        for u in s:
            upc_to_ca.setdefault(u, set()).add(j)
    for j, s in enumerate(ca.ca_models):
        for t in s:
            if df_ca[t] <= 3:
                tok_to_ca.setdefault(t, set()).add(j)

    rows = []
    for start in range(0, len(us), chunk):
        stop = min(start + chunk, len(us))
        rows += _candidate_rows(us, ca, start, stop, us_str_all, ca_str, us_comp_all, ca_comp_str, vec, ca_tfidf,
                                cad, upc_to_ca, tok_to_ca, df_us, df_ca)
    return pd.DataFrame(rows)


def _candidate_rows(us, ca, start, stop, us_str_all, ca_str, us_comp_all, ca_comp_str, vec, ca_tfidf, cad,
                    upc_to_ca, tok_to_ca, df_us, df_ca):
    """Candidate pairs and features for left-register rows start..stop-1 (row indices i stay global)."""
    us_str = us_str_all
    title = process.cdist(us_str_all[start:stop], ca_str, scorer=fuzz.token_set_ratio, workers=-1).astype(np.float32)
    comp = process.cdist(us_comp_all[start:stop], ca_comp_str, scorer=fuzz.partial_ratio, workers=-1).astype(np.float32)
    desc = (vec.transform(us.us_desc.iloc[start:stop]) @ ca_tfidf.T).toarray().astype(np.float32)
    usd = pd.to_datetime(us.us_date.iloc[start:stop]).values
    dd = ((cad[None, :] - usd[:, None]).astype("timedelta64[D]").astype(int))
    in_window = np.abs(dd) <= WINDOW
    block = np.where(in_window, 0.5 * title / 100 + 0.5 * desc, -1)

    rows = []
    for li, i in enumerate(range(start, stop)):
        title_i, comp_i, desc_i, dd_i, win_i, block_i = title[li], comp[li], desc[li], dd[li], in_window[li], block[li]
        top = np.argsort(-block_i)[:K]
        cands = {int(j) for j in top if block_i[j] >= 0}
        for u in us.us_upcs[i]:
            cands |= upc_to_ca.get(u, set())
        rare_us = {t for t in us.us_models[i] if df_us[t] <= 3}
        for t in rare_us:
            cands |= {j for j in tok_to_ca.get(t, set()) if win_i[j]}
        order_title = {j: r for r, j in enumerate(sorted(cands, key=lambda j: -title_i[j]))}
        order_desc = {j: r for r, j in enumerate(sorted(cands, key=lambda j: -desc_i[j]))}
        hz_us = hazard_set(us.us_hazard[i])
        for j in cands:
            shared = rare_us & {t for t in ca.ca_models[j] if df_ca[t] <= 3}
            union = us.us_models[i] | ca.ca_models[j]
            hz_ca = hazard_set(ca.ca_hazard[j])
            rows.append({
                "i": i, "j": j,
                "title_set": title_i[j] / 100,
                "title_sort": fuzz.token_sort_ratio(us_str[i], ca_str[j]) / 100,
                "title_partial": fuzz.partial_ratio(us_str[i], ca_str[j]) / 100,
                "title_rank": order_title[j],
                "company": comp_i[j] / 100,
                "desc_cos": float(desc_i[j]),
                "desc_rank": order_desc[j],
                "model_shared": len(shared),
                "model_jacc": len(us.us_models[i] & ca.ca_models[j]) / len(union) if union else 0.0,
                "barcode": float(bool(us.us_upcs[i] & ca.ca_upcs[j])),
                "hazard_jacc": len(hz_us & hz_ca) / len(hz_us | hz_ca) if (hz_us | hz_ca) else 0.0,
                "origin_match": origin_match(us.us_origin[i], ca.ca_origin[j]),
                "abs_days": abs(int(dd_i[j])),
                "lag_days": int(dd_i[j]),
                "block_score": float(block_i[j]),
            })
    return rows


# %% evaluation
def prf(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return p, r, f


def best_threshold(y, scores):
    """Threshold maximising F1; ties broken by taking the middle of the best plateau."""
    ts = np.unique(scores)  # raw values, so `scores >= t` can always select exactly the top scores
    if len(ts) > 400:
        ts = np.unique(np.quantile(scores, np.linspace(0, 1, 400)))
    fs = np.array([prf(y, scores >= t)[2] for t in ts])
    best = ts[np.isclose(fs, fs.max())]
    return float(best[len(best) // 2])


def oof_scores(factory, X, y, groups, n_splits=5):
    """Out-of-fold probabilities with folds grouped by US recall (no recall in train and validation at once)."""
    from sklearn.model_selection import GroupKFold
    s = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = factory()
        m.fit(X.iloc[tr], y.iloc[tr])
        s[va] = m.predict_proba(X.iloc[va])[:, 1]
    return s


def top1_accuracy(df, scores):
    d = df.assign(s=scores)
    ok = d.loc[d.groupby("i").s.idxmax()].y
    return ok.mean()


def abstention_fpr(df, pred):
    """Partner-removed test: drop each US recall's true partner(s); share of US recalls where something
    is still predicted as a match. A good matcher should say 'no match' (lower is better)."""
    d = df.assign(pred=np.asarray(pred, bool))
    d = d[d.y == 0]
    return d.groupby("i").pred.any().mean()


MODEL_FACTORIES = {
    "logistic_regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": lambda: RandomForestClassifier(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
                                                    random_state=SEED, n_jobs=-1),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED),
}


# ---- CLI ----
def main():
    us_path, bulk_path, pages_path, old_map_path, out_dir = sys.argv[1:6]
    os.makedirs(out_dir, exist_ok=True)
    us = load_us(us_path)
    ca = load_ca(bulk_path, pages_path)
    ca = ca[ca.ca_date >= SINCE].reset_index(drop=True)
    print(f"US recalls since {SINCE}: {len(us)}; Canadian consumer recalls: {len(ca)}")
    key = answer_key_pairs(us, ca, old_map_path)
    key_us = {i for i, _ in key}

    cand = build_candidates(us, ca)
    cand["y"] = [int((i, j) in key) for i, j in zip(cand.i, cand.j)]
    cand["us_id"] = us.us_id.values[cand.i]
    cand["ca_nid"] = ca.ca_nid.values[cand.j]
    cand["label_known"] = cand.i.isin(key_us)  # y is only trustworthy for US recalls with a declared partner
    cand.to_csv(os.path.join(out_dir, "candidate_pairs.csv"), index=False)
    found = set(zip(cand.i[cand.y == 1], cand.j[cand.y == 1]))
    print(f"Candidates: {len(cand)} pairs for {cand.i.nunique()} US recalls "
          f"(avg {len(cand) / cand.i.nunique():.1f} per recall)")
    print(f"Blocking recall: {len(found)}/{len(key)} answer-key pairs kept = {len(found) / max(1, len(key)):.1%}")

    lab = cand[cand.i.isin(key_us)].copy()
    lab["us_date"] = us.us_date.values[lab.i]
    lab.to_csv(os.path.join(out_dir, "labelled_pairs.csv"), index=False)
    train = lab[lab.us_date < SPLIT_DATE]
    test = lab[lab.us_date >= SPLIT_DATE]
    print(f"Labelled pairs: train {len(train)} ({train.y.sum()} pos, {train.i.nunique()} US recalls), "
          f"test {len(test)} ({test.y.sum()} pos, {test.i.nunique()} US recalls)")

    feats = [f for g in FEATURE_GROUPS.values() for f in g]
    results = []

    def record(name, kind, y, scores, pred, df, pred_no_partner=None):
        p, r, f = prf(y, pred)
        ap = average_precision_score(y, scores) if len(np.unique(y)) > 1 else float("nan")
        results.append({"model": name, "kind": kind, "precision": p, "recall": r, "f1": f, "pr_auc": ap,
                        "top1_acc": top1_accuracy(df, scores),
                        "abstain_fpr": abstention_fpr(df, pred if pred_no_partner is None else pred_no_partner)})

    # baselines
    yt = test.y.values
    record("majority (never match)", "baseline", yt, np.zeros(len(test)), np.zeros(len(test), bool), test)
    record("exact barcode", "baseline", yt, test.barcode.values, test.barcode.values >= 1, test)
    t = best_threshold(train.y.values, train.title_set.values)
    record(f"title similarity >= {t:.2f}", "baseline", yt, test.title_set.values, test.title_set.values >= t, test)
    top1 = test.groupby("i").block_score.transform("max") == test.block_score
    # with the partner removed, top-1 always picks the best remaining candidate
    neg = test[test.y == 0]
    top1_np = (neg.groupby("i").block_score.transform("max") == neg.block_score).reindex(test.index, fill_value=False)
    record("top-1 by blocking score", "baseline", yt, test.block_score.values, top1.values, test, top1_np.values)

    # models: threshold chosen on out-of-fold predictions within the training years
    fitted = {}
    for name, factory in MODEL_FACTORIES.items():
        thr = best_threshold(train.y.values, oof_scores(factory, train[feats], train.y, train.i))
        mdl = factory().fit(train[feats], train.y)
        s = mdl.predict_proba(test[feats])[:, 1]
        record(f"{name} (thr {thr:.2f})", "model", yt, s, s >= thr, test)
        fitted[name] = (mdl, thr)

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(out_dir, "experiment_results.csv"), index=False)
    print("\n=== Test set (US recalls 2023+) ===")
    print(res.round(3).to_string(index=False))

    # ablations on gradient boosting
    abl = []

    abl_factory = MODEL_FACTORIES[ABLATION_MODEL]

    def run(feature_list, label):
        thr = best_threshold(train.y.values, oof_scores(abl_factory, train[feature_list], train.y, train.i))
        mdl = abl_factory().fit(train[feature_list], train.y)
        s = mdl.predict_proba(test[feature_list])[:, 1]
        p, r, f = prf(yt, s >= thr)
        abl.append({"setting": label, "n_features": len(feature_list), "precision": p, "recall": r, "f1": f,
                    "pr_auc": average_precision_score(yt, s), "top1_acc": top1_accuracy(test, s),
                    "abstain_fpr": abstention_fpr(test, s >= thr)})

    run(feats, "all features")
    for g, fs in FEATURE_GROUPS.items():
        run([f for f in feats if f not in fs], f"without {g}")
    for g, fs in FEATURE_GROUPS.items():
        run(fs, f"only {g}")
    run(feats + DATE_FEATURES, "all + date gap (leakage check)")
    abl = pd.DataFrame(abl)
    abl.to_csv(os.path.join(out_dir, "ablation_results.csv"), index=False)
    print(f"\n=== Ablations ({ABLATION_MODEL}, test set) ===")
    print(abl.round(3).to_string(index=False))

    # apply: train on all labelled pairs, score US recalls NOT declared joint
    best_name = max(fitted, key=lambda n: res.loc[res.model.str.startswith(n), "pr_auc"].iloc[0])
    thr = best_threshold(lab.y.values, oof_scores(MODEL_FACTORIES[best_name], lab[feats], lab.y, lab.i))
    final = MODEL_FACTORIES[best_name]().fit(lab[feats], lab.y)
    unl = cand[~cand.i.isin(key_us)].copy()
    # also exclude Canadian notices already claimed by a declared joint recall
    claimed = {j for _, j in key}
    unl = unl[~unl.j.isin(claimed)]
    unl["p"] = final.predict_proba(unl[feats])[:, 1]
    pred = unl[unl.p >= thr].sort_values("p", ascending=False)
    pred = pred.drop_duplicates("i").drop_duplicates("j")  # one-to-one, greedy by probability
    pred = pred.assign(
        us_id=us.us_id.values[pred.i], us_date=us.us_date.values[pred.i], us_title=us.us_title.values[pred.i],
        us_url=us.us_url.values[pred.i], ca_nid=ca.ca_nid.values[pred.j], ca_date=ca.ca_date.values[pred.j],
        ca_title=ca.ca_title.values[pred.j], ca_url=ca.ca_url.values[pred.j], ca_category=ca.ca_category.values[pred.j],
        us_origin=us.us_origin.values[pred.i],
    )
    cols = ["p", "lag_days", "us_id", "us_date", "ca_nid", "ca_date", "us_title", "ca_title", "ca_category",
            "us_origin", "us_url", "ca_url"] + feats
    pred[cols].to_csv(os.path.join(out_dir, "predicted_nonjoint_matches.csv"), index=False, encoding="utf-8")
    print(f"\nBest model: {best_name}, threshold {thr:.2f}")
    print(f"US recalls not declared joint: {us.index.difference(list(key_us)).size}; "
          f"predicted Canadian matches (one-to-one): {len(pred)}")

    # stratified annotation sample: high / medium / just-above-threshold probabilities
    edges = sorted({thr - 1e-9, max(thr, 0.7), max(thr, 0.9), 1.0001})
    labels = ["low", "mid", "high"][-(len(edges) - 1):]
    binned = pred.assign(bin=pd.cut(pred.p, bins=edges, labels=labels).astype(str))
    sample = pd.concat([g.sample(min(len(g), 20), random_state=SEED) for _, g in binned.groupby("bin")])
    sample = sample[["bin", "p", "lag_days", "us_title", "ca_title", "us_date", "ca_date", "us_url", "ca_url"]]
    sample.insert(0, "label_same_product", "")
    sample.to_csv(os.path.join(out_dir, "annotation_sample.csv"), index=False, encoding="utf-8")
    print(f"Annotation sample written: {len(sample)} pairs")

    # joint (answer key) lags for comparison
    jl = pd.Series([int((pd.Timestamp(ca.ca_date[j]) - pd.Timestamp(us.us_date[i])).days) for i, j in key])
    pl = pred.lag_days
    for label, s in (("Declared joint recalls", jl), ("Predicted non-joint matches", pl)):
        print(f"{label} (n={len(s)}): same day {(s == 0).mean():.1%}; |lag|<=7d {(s.abs() <= 7).mean():.1%}; "
              f"Canada later >30d {(s > 30).mean():.1%}; US later >30d {(s < -30).mean():.1%}; "
              f"median {s.median():.0f}; median |lag| {s.abs().median():.0f}")
    summary = {"n_us": len(us), "n_ca": len(ca), "n_key_pairs": len(key), "blocking_recall": len(found) / max(1, len(key)),
               "best_model": best_name, "threshold": float(thr), "n_predicted_nonjoint": int(len(pred)),
               "joint_lags": jl.tolist(), "pred_lags": pl.tolist()}
    with open(os.path.join(out_dir, "experiment_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f)


if __name__ == "__main__":
    main()
