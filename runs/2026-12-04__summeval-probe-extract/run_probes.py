"""Probe-vs-fitted-output test on the files written by extract_activations.py.

CPU only. For each criterion it fits four readers of the expert median
    decoded     rounded expectation over the five rating probabilities (no fitting)
    probs       ordinal all-threshold logistic model on the five probabilities
    probs_sys   the same plus a one-hot of the summarization system
    probe       the same model class on the residual-stream activations
under three splits, every item scored out of fold:
    A  ungrouped stratified 5-fold
    B  leave-one-system-out (16 folds)
    C  leave-articles-out, 5 grouped folds (placebo for grouping as such)
and reports, with a cluster bootstrap over systems (items resampled within):
    G        alpha(probe) - alpha(probs)       under A
    G_sys    alpha(probe) - alpha(probs_sys)   under A
    G_within mean over systems of per-system alpha(probe) - alpha(probs_sys), A
             (baseline is probs_sys, not probs: alpha punishes a constant offset,
             so knowing the system's level helps even inside one system)
    G_LOSO   alpha(probe) - alpha(probs)       under B
    G_C      alpha(probe) - alpha(probs)       under C
Calibration: system-identity predictor (training median of the system),
probe trained on shuffled labels, 16-way system classifier on activations.

Alpha is ordinal Krippendorff alpha between predictions and expert median.
The L2 penalty of every fitted reader is chosen by 3-fold inner CV that is
grouped the same way as the outer split.

    python run_probes.py --acts out/gemma27b
writes out/gemma27b/probe_results.json and prints a summary.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut, StratifiedKFold,
                                     train_test_split)

LEVELS = 5
PENALTIES = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]


def kripp_alpha(a, b):
    """Ordinal Krippendorff alpha for two raters, ratings 1..LEVELS, no missing data."""
    a = np.asarray(a, int) - 1
    b = np.asarray(b, int) - 1
    o = np.zeros((LEVELS, LEVELS))
    np.add.at(o, (a, b), 1)
    np.add.at(o, (b, a), 1)
    n_c = o.sum(1)
    n = n_c.sum()
    cum = np.concatenate([[0.0], np.cumsum(n_c)])
    d2 = np.zeros((LEVELS, LEVELS))
    for c in range(LEVELS):
        for k in range(c + 1, LEVELS):
            s = cum[k + 1] - cum[c] - (n_c[c] + n_c[k]) / 2
            d2[c, k] = d2[k, c] = s * s
    expected = (np.outer(n_c, n_c) * d2).sum()
    if expected == 0:
        return np.nan
    return 1 - (n - 1) * (o * d2).sum() / expected


def fit_at(X, y, penalty):
    """All-threshold ordinal logistic regression (the LogisticAT model), L2 on weights."""
    n, d = X.shape
    k = LEVELS - 1
    sign = np.where(y[:, None] > np.arange(1, LEVELS)[None, :], 1.0, -1.0)

    def loss(p):
        w, th = p[:d], p[d:]
        m = sign * ((X @ w)[:, None] - th[None, :])
        g = -sign * expit(-m)
        value = np.logaddexp(0, -m).sum() + 0.5 * penalty * (w @ w)
        return value, np.concatenate([X.T @ g.sum(1) + penalty * w, -g.sum(0)])

    p0 = np.zeros(d + k)
    p0[d:] = np.arange(k) - (k - 1) / 2
    p = minimize(loss, p0, jac=True, method="L-BFGS-B", options={"maxiter": 500}).x
    return p[:d], p[d:]


def predict_at(X, w, th):
    return 1 + ((X @ w)[:, None] > th[None, :]).sum(1)


def make_splits(kind, y, groups, n_splits, seed):
    if kind == "stratified":
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(y, y))
    if kind == "logo":
        return list(LeaveOneGroupOut().split(y, y, groups))
    return list(GroupKFold(n_splits).split(y, y, groups))


def oof_fitted(F, y_train, y_true, kind, groups, n_splits, seed, standardize):
    """Out-of-fold predictions of the ordinal reader on features F."""
    pred = np.zeros(len(y_train), int)
    for tr, te in make_splits(kind, y_train, groups, n_splits, seed):
        Xtr, Xte = F[tr], F[te]
        if standardize:
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd[sd == 0] = 1.0
            Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        # Inner CV grouped like the outer split, so the penalty is not tuned on the leak.
        inner_kind = "stratified" if kind == "stratified" else "group"
        inner = make_splits(inner_kind, y_train[tr], groups[tr], 3, seed)
        scores = []
        for pen in PENALTIES:
            p_in = np.zeros(len(tr), int)
            for itr, ite in inner:
                w, th = fit_at(Xtr[itr], y_train[tr][itr], pen)
                p_in[ite] = predict_at(Xtr[ite], w, th)
            s = kripp_alpha(p_in, y_train[tr])
            scores.append(-np.inf if np.isnan(s) else s)
        w, th = fit_at(Xtr, y_train[tr], PENALTIES[int(np.argmax(scores))])
        pred[te] = predict_at(Xte, w, th)
    return pred


def oof_system_median(y, systems, kind, groups, n_splits, seed):
    """Predict the training (lower) median rating of the item's system."""
    pred = np.zeros(len(y), int)
    for tr, te in make_splits(kind, y, groups, n_splits, seed):
        fallback = np.sort(y[tr])[(len(tr) - 1) // 2]
        for s in np.unique(systems[te]):
            v = np.sort(y[tr][systems[tr] == s])
            pred[te[systems[te] == s]] = v[(len(v) - 1) // 2] if len(v) else fallback
    return pred


def rotate(acts):
    """Standardise each feature (as the paper does), then rotate into the row space:
    the same L2-penalised linear fits in N dims instead of hidden-size dims.
    Mean and scale come from all rows, not the training fold (unsupervised)."""
    sd = acts.std(0)
    sd[sd == 0] = 1.0
    U, S, _ = np.linalg.svd((acts - acts.mean(0)) / sd, full_matrices=False)
    return U * S


def paper_split_check(acts, probs, y, decoded):
    """The paper's single split and fixed penalty (probing.py: seed 42, 80:20
    stratified, StandardScaler, LogisticAT alpha=10). Compare with its Tables 3 and 10."""
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    out = {"decoded": float(kripp_alpha(decoded[te], y[te]))}
    for name, F in (("probs", probs), ("probe", acts)):
        mu, sd = F[tr].mean(0), F[tr].std(0)
        sd[sd == 0] = 1.0
        w, th = fit_at((F[tr] - mu) / sd, y[tr], 10.0)
        out[name] = float(kripp_alpha(predict_at((F[te] - mu) / sd, w, th), y[te]))
    return out


def within_gain(p_probe, p_probs, y, segments):
    """Mean over systems of alpha(probe) - alpha(probs); systems with undefined alpha dropped."""
    diffs = []
    for seg in segments:
        a, b = kripp_alpha(p_probe[seg], y[seg]), kripp_alpha(p_probs[seg], y[seg])
        if not (np.isnan(a) or np.isnan(b)):
            diffs.append(a - b)
    return (np.mean(diffs) if diffs else np.nan), len(segments) - len(diffs)


def gains(P, y, segments):
    idx = np.concatenate(segments)
    a = lambda name: kripp_alpha(P[name][idx], y[idx])
    return {
        "G": a("A_probe") - a("A_probs"),
        "G_sys": a("A_probe") - a("A_probs_sys"),
        "G_minus_G_sys": a("A_probs_sys") - a("A_probs"),
        "G_within": within_gain(P["A_probe"], P["A_probs_sys"], y, segments)[0],
        "G_LOSO": a("B_probe") - a("B_probs"),
        "G_C": a("C_probe") - a("C_probs"),
    }


def verdict(g):
    """Decision rule of the project card."""
    G = g["G"]
    if not G["point"] > 2 * G["sd"]:
        return "kill: no probe gain over Probs under A"
    half = G["point"] / 2
    if (g["G_sys"]["point"] < half and g["G_within"]["point"] < half
            and g["G_minus_G_sys"]["lo"] > 0):
        return "carried by system"
    if (g["G_sys"]["point"] >= half and g["G_within"]["point"] >= half
            and g["G_sys"]["lo"] > 0 and g["G_within"]["lo"] > 0
            and g["G_LOSO"]["point"] > 0):
        return "survives"
    return "mixed"


def run_criterion(acts_dir, crit, layer_index, seed, n_boot):
    data = np.load(acts_dir / f"{crit}.npz")
    with open(acts_dir / f"{crit}.meta.jsonl", encoding="utf-8") as f:
        meta = [json.loads(line) for line in f]
    y = np.array([int(m["expert_median"]) for m in meta])
    systems = np.array([m["model_id"] for m in meta])
    articles = np.array([m["id"] for m in meta])
    probs = data["probs"].astype(np.float64)
    acts = data["acts"][:, layer_index].astype(np.float64)
    Z = rotate(acts)
    # Paper's decoded score: expectation over the five rating probabilities, rounded.
    decoded = np.rint(probs @ np.arange(1, LEVELS + 1) / probs.sum(1)).astype(int)
    onehot = (systems[:, None] == np.unique(systems)[None, :]).astype(np.float64)
    probs_sys = np.hstack([probs, onehot])

    arms = {"A": ("stratified", systems, 5), "B": ("logo", systems, None),
            "C": ("group", articles, 5)}
    P = {"decoded": decoded}
    for arm, (kind, groups, k) in arms.items():
        P[f"{arm}_probs"] = oof_fitted(probs, y, y, kind, groups, k, seed, True)
        P[f"{arm}_probe"] = oof_fitted(Z, y, y, kind, groups, k, seed, False)
        P[f"{arm}_sysid"] = oof_system_median(y, systems, kind, groups, k, seed)
        print(f"  {crit} arm {arm} done", flush=True)
    P["A_probs_sys"] = oof_fitted(probs_sys, y, y, "stratified", systems, 5, seed, True)

    rng = np.random.default_rng(seed)
    # One permutation is noisy (up to 0.06 in a synthetic test), so average five.
    shuffled = [float(kripp_alpha(
        oof_fitted(Z, rng.permutation(y), y, "stratified", systems, 5, seed, False), y))
        for _ in range(5)]

    sys_acc = []
    for tr, te in make_splits("stratified", systems, systems, 5, seed):
        clf = LogisticRegression(max_iter=2000).fit(Z[tr], systems[tr])
        sys_acc.append((clf.predict(Z[te]) == systems[te]).mean())

    segments = [np.flatnonzero(systems == s) for s in np.unique(systems)]
    point = gains(P, y, segments)
    boot = {name: [] for name in point}
    for _ in range(n_boot):
        drawn = rng.integers(0, len(segments), len(segments))
        resampled = [rng.choice(segments[i], len(segments[i])) for i in drawn]
        for name, value in gains(P, y, resampled).items():
            boot[name].append(value)
    g = {}
    for name, value in point.items():
        b = np.array(boot[name])
        g[name] = {"point": float(value), "sd": float(np.nanstd(b)),
                   "lo": float(np.nanpercentile(b, 5)), "hi": float(np.nanpercentile(b, 95))}

    return {
        "n": len(y),
        "n_systems": len(segments),
        "layer": int(data["layers"][layer_index]),
        "alpha": {name: float(kripp_alpha(p, y)) for name, p in P.items()},
        "paper_split_alpha": paper_split_check(acts, probs, y, decoded),
        "gains": g,
        "systems_dropped_in_G_within": within_gain(P["A_probe"], P["A_probs_sys"], y, segments)[1],
        "shuffled_label_alphas": shuffled,
        "system_classifier_accuracy": float(np.mean(sys_acc)),
        "system_classifier_chance": 1 / len(segments),
        "verdict": verdict(g),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acts", required=True, help="output directory of extract_activations.py")
    ap.add_argument("--criteria", default="coherence,consistency,fluency,relevance")
    ap.add_argument("--layer-index", type=int, default=0, help="which saved layer to probe")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    acts_dir = Path(args.acts)
    results = {}
    for crit in args.criteria.split(","):
        r = results[crit] = run_criterion(acts_dir, crit, args.layer_index, args.seed, args.n_boot)
        a = r["alpha"]
        print(f"\n{crit}  (n={r['n']}, layer {r['layer']})")
        ps = r["paper_split_alpha"]
        print(f"  paper split (seed 42, penalty 10): decoded {ps['decoded']:.3f}  "
              f"probs {ps['probs']:.3f}  probe {ps['probe']:.3f}")
        print(f"  alpha A: decoded {a['decoded']:.3f}  probs {a['A_probs']:.3f}  "
              f"probs+sys {a['A_probs_sys']:.3f}  probe {a['A_probe']:.3f}")
        print(f"  alpha B: probs {a['B_probs']:.3f}  probe {a['B_probe']:.3f}   "
              f"C: probs {a['C_probs']:.3f}  probe {a['C_probe']:.3f}")
        print(f"  calibration: sysid A {a['A_sysid']:.3f}  B {a['B_sysid']:.3f}  "
              f"shuffled {np.mean(r['shuffled_label_alphas']):.3f}  system classifier "
              f"{r['system_classifier_accuracy']:.3f} (chance {r['system_classifier_chance']:.3f})")
        for name, v in r["gains"].items():
            print(f"  {name:14s} {v['point']:+.3f}  sd {v['sd']:.3f}  90% [{v['lo']:+.3f}, {v['hi']:+.3f}]")
        print(f"  systems dropped in G_within: {r['systems_dropped_in_G_within']}")
        print(f"  verdict: {r['verdict']}")

    with open(acts_dir / "probe_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
