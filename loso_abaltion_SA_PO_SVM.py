#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

DEFAULT_DATA = os.environ.get(
    "EEG_FEATURE_XLSX",
    os.path.join("data", "micro1.xlsx")
)
DEFAULT_SHEET = os.environ.get("EEG_FEATURE_SHEET")
CHANCE = 100.0 / 3.0

METRICS = [
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall"),
    ("f1", "F1-score"),
]

SUBJECT_NAME_KEYS = [
    "subject", "subject_id", "sub", "sub_id", "subid", "participant",
    "participant_id", "id",
]

ID_COLUMN_NAMES = [
    "segment", "segment_id", "epoch", "epoch_id", "trial", "trial_id",
    "index", "idx", "id", "no", "num", "row", "unnamed: 0",
]


class ParrotOptimizer(object):
    def __init__(self, n_population=8, n_iterations=15, dim=2,
                 lower=None, upper=None, seed=0):
        self.n_population = int(n_population)
        self.n_iterations = int(n_iterations)
        self.dim = int(dim)
        self.lower = np.asarray(lower if lower is not None else [1e-3, 1e-3], dtype=float)
        self.upper = np.asarray(upper if upper is not None else [1e2, 1e2], dtype=float)
        self.gamma = 1.5
        self.rng = np.random.RandomState(seed)
        self.population = self._initialize_population()
        self.fitness = np.full(self.n_population, -np.inf)
        self.best_solution = None
        self.best_fitness = -np.inf
        self.history = []

    def _tent_map(self, length, mu=2.0, x0=0.3):
        seq = np.zeros(length)
        seq[0] = x0
        for i in range(1, length):
            if seq[i - 1] < 0.5:
                seq[i] = mu * seq[i - 1]
            else:
                seq[i] = mu * (1.0 - seq[i - 1])
            if seq[i] < 1e-6 or abs(seq[i] - 0.5) < 1e-6:
                seq[i] += 1e-8
        return seq

    def _initialize_population(self):
        pop = np.zeros((self.n_population, self.dim))
        for d in range(self.dim):
            x0 = (0.3 + (d + 1) * 0.07) % 1.0
            if abs(x0 - 0.5) < 1e-6:
                x0 = 0.500001
            seq = self._tent_map(self.n_population, 2.0, x0)
            pop[:, d] = self.lower[d] + seq * (self.upper[d] - self.lower[d])
        return pop

    def _boundary(self, pos):
        for i in range(self.dim):
            if pos[i] < self.lower[i]:
                pos[i] = self.lower[i] + self.rng.rand() * 0.1 * (self.upper[i] - self.lower[i])
            elif pos[i] > self.upper[i]:
                pos[i] = self.upper[i] - self.rng.rand() * 0.1 * (self.upper[i] - self.lower[i])
        return pos

    def _levy(self, dim):
        beta = self.gamma
        sigma = (math.gamma(1 + beta) * np.sin(np.pi * beta / 2.0) /
                 (math.gamma((1 + beta) / 2.0) * beta * 2.0 ** ((beta - 1) / 2.0))) ** (1.0 / beta)
        u = self.rng.randn(dim) * sigma
        v = self.rng.randn(dim)
        return u / (np.abs(v) ** (1.0 / beta))

    def _foraging(self, cur, best, mean_pos, t, T):
        levy = self._levy(self.dim)
        coeff = self.rng.rand() * (1.0 - t / T) ** (2.0 * t / T)
        return self._boundary(cur + (cur - best) * levy + coeff * mean_pos)

    def _staying(self, cur, best, t, T):
        levy = self._levy(self.dim)
        return self._boundary(cur + best * levy + self.rng.rand(self.dim))

    def _communicating(self, cur, best, mean_pos, rand_pos, t, T):
        if self.rng.rand() < 0.5:
            new = best + self.rng.rand() * (mean_pos - cur) + self.rng.rand() * (rand_pos - cur)
        else:
            sign = -1.0 if self.rng.rand() < 0.5 else 1.0
            new = cur + self.rng.rand() * (best - cur) + self.rng.rand() * sign * (best - cur)
        return self._boundary(new)

    def _fear(self, cur, best, t, T):
        c1 = self.rng.rand() * np.cos(0.5 * np.pi * t / T)
        c2 = np.cos(self.rng.rand() * np.pi)
        return self._boundary(cur + c1 * (best - cur) + c2 * (t / T) ** (2.0 / T) * (cur - best))

    def optimize(self, objective):
        for i in range(self.n_population):
            self.fitness[i] = objective(self.population[i])
            if self.fitness[i] > self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_solution = self.population[i].copy()
        self.history.append(self.best_fitness)

        for it in range(self.n_iterations):
            mean_pos = np.mean(self.population, axis=0)
            for i in range(self.n_population):
                ridx = self.rng.randint(0, self.n_population)
                while ridx == i:
                    ridx = self.rng.randint(0, self.n_population)
                b = self.rng.randint(1, 5)
                if b == 1:
                    new = self._foraging(self.population[i], self.best_solution, mean_pos,
                                         it + 1, self.n_iterations)
                elif b == 2:
                    new = self._staying(self.population[i], self.best_solution,
                                        it + 1, self.n_iterations)
                elif b == 3:
                    new = self._communicating(self.population[i], self.best_solution, mean_pos,
                                              self.population[ridx], it + 1, self.n_iterations)
                else:
                    new = self._fear(self.population[i], self.best_solution,
                                     it + 1, self.n_iterations)
                f = objective(new)
                if f > self.fitness[i]:
                    self.population[i] = new
                    self.fitness[i] = f
                    if f > self.best_fitness:
                        self.best_fitness = f
                        self.best_solution = new.copy()
            self.history.append(self.best_fitness)
        return self.best_solution, self.history


def stat_attention_weights(X, y, random_state=42):
    f_vals, _ = f_classif(X, y)
    f_vals = np.nan_to_num(f_vals, nan=0.0, posinf=0.0, neginf=0.0)
    f_vals = np.clip(f_vals, 0.0, None)
    f_w = f_vals / f_vals.max() if f_vals.max() > 0 else np.ones_like(f_vals)

    mi = mutual_info_classif(X, y, random_state=random_state)
    mi = np.nan_to_num(mi, nan=0.0, posinf=0.0, neginf=0.0)
    mi = np.clip(mi, 0.0, None)
    mi_w = mi / mi.max() if mi.max() > 0 else np.ones_like(mi)

    w = 0.6 * f_w + 0.4 * mi_w
    e = np.exp(w - np.max(w))
    s = e.sum()
    return e / s if s > 0 else np.ones_like(e) / len(e)


class FoldPipeline(object):
    def __init__(self, use_sa=True, n_select=None, random_state=42):
        self.use_sa = bool(use_sa)
        self.n_select = int(n_select) if n_select else None
        self.random_state = random_state
        self.med_ = None
        self.scaler_ = None
        self.idx_ = None
        self.w_ = None
        self.full_w_ = None

    def _impute(self, X):
        X = np.array(X, dtype=float, copy=True)
        bad = ~np.isfinite(X)
        if bad.any():
            for j in np.where(bad.any(axis=0))[0]:
                X[bad[:, j], j] = self.med_[j]
        return X

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.med_ = np.nanmedian(X, axis=0)
        self.med_ = np.where(np.isfinite(self.med_), self.med_, 0.0)
        Xf = self._impute(X)

        self.scaler_ = StandardScaler().fit(Xf)
        Xs = self.scaler_.transform(Xf)

        d = Xs.shape[1]
        if self.use_sa:
            self.full_w_ = stat_attention_weights(Xs, y, self.random_state)
            if self.n_select:
                k = int(max(1, min(self.n_select, d)))
                idx = np.argsort(self.full_w_)[::-1][:k]
            else:
                idx = np.arange(d)
            w = self.full_w_[idx].copy()
            s = w.sum()
            w = w / s if s > 0 else np.ones_like(w) / len(w)
        else:
            self.full_w_ = np.ones(d) / d
            idx = np.arange(d)
            w = np.ones(d)
        self.idx_ = np.asarray(idx, dtype=int)
        self.w_ = np.asarray(w, dtype=float)
        return self

    def transform(self, X):
        Xf = self._impute(np.asarray(X, dtype=float))
        return self.scaler_.transform(Xf)[:, self.idx_] * self.w_


def apply_subject_norm(X, subjects):
    X = np.asarray(X, dtype=float)
    out = np.empty_like(X)
    subjects = np.asarray(subjects)
    for s in np.unique(subjects):
        m = subjects == s
        block = X[m]
        mu = np.nanmean(block, axis=0)
        sd = np.nanstd(block, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
        out[m] = (block - mu) / sd
    return out


def make_loso_folds(subjects):
    subjects = np.asarray(subjects)
    return [(np.where(subjects != s)[0], np.where(subjects == s)[0])
            for s in np.unique(subjects)]


def make_group_folds(y, groups, n_splits, seed=0):
    y = np.asarray(y)
    groups = np.asarray(groups)
    classes = np.unique(y)
    cidx = dict((c, i) for i, c in enumerate(classes))
    uniq = np.unique(groups)
    n_splits = int(min(n_splits, len(uniq)))

    rng = np.random.RandomState(seed)
    order = uniq.copy()
    rng.shuffle(order)

    total = np.array([float(np.sum(y == c)) for c in classes])
    target = np.maximum(total / float(n_splits), 1.0)
    counts = np.zeros((n_splits, len(classes)))
    assign = {}

    for g in order:
        m = groups == g
        v = np.zeros(len(classes))
        for c in y[m]:
            v[cidx[c]] += 1.0
        best_f, best_cost = 0, np.inf
        for f in range(n_splits):
            c = counts[f] + v
            cost = float(np.sum(((c - target) / target) ** 2)) + 1e-3 * float(np.sum(c))
            if cost < best_cost:
                best_cost, best_f = cost, f
        counts[best_f] += v
        assign[g] = best_f

    fold_of = np.array([assign[g] for g in groups])
    folds = []
    for f in range(n_splits):
        te = np.where(fold_of == f)[0]
        tr = np.where(fold_of != f)[0]
        if len(te) == 0 or len(np.unique(y[tr])) < 2:
            continue
        folds.append((tr, te))
    return folds


class ModelSpec(object):
    def __init__(self, name, use_sa=False, tuner="fixed", n_select=None,
                 fixed=None, po_log_scale=None):
        self.name = name
        self.use_sa = use_sa
        self.tuner = tuner
        self.n_select = n_select
        self.fixed = dict(fixed or {})
        self.po_log_scale = po_log_scale


C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
GAMMA_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


def build_classifier(params, seed=0):
    p = dict(params or {})
    return SVC(kernel="rbf", C=float(p.get("C", 1.0)),
               gamma=p.get("gamma", "scale"), random_state=seed)


def tune_rbf(X, y, groups, spec, seed, po_pop, po_iter, inner_splits, log_scale):
    if groups is not None:
        folds = make_group_folds(y, groups, inner_splits, seed)
    else:
        cnt = np.bincount(pd.factorize(y)[0])
        n_sp = int(max(2, min(inner_splits, int(cnt.min()))))
        folds = list(StratifiedKFold(n_splits=n_sp, shuffle=True,
                                     random_state=seed).split(X, y))

    prepped = []
    for tr, va in folds:
        fp = FoldPipeline(spec.use_sa, spec.n_select, seed).fit(X[tr], y[tr])
        prepped.append((fp.transform(X[tr]), y[tr], fp.transform(X[va]), y[va]))

    def score(C, gamma):
        if not np.isfinite(C) or not np.isfinite(gamma) or C <= 0 or gamma <= 0:
            return 0.0
        accs = []
        for Xa, ya, Xb, yb in prepped:
            try:
                clf = SVC(kernel="rbf", C=float(C), gamma=float(gamma))
                clf.fit(Xa, ya)
                accs.append(float(accuracy_score(yb, clf.predict(Xb))))
            except Exception:
                accs.append(0.0)
        return float(np.mean(accs)) if accs else 0.0

    if spec.tuner == "grid":
        best, best_s = None, -1.0
        for C in C_GRID:
            for g in GAMMA_GRID:
                s = score(C, g)
                if s > best_s:
                    best_s, best = s, (C, g)
        return {"C": float(best[0]), "gamma": float(best[1])}

    if log_scale:
        po = ParrotOptimizer(po_pop, po_iter, 2, [-3.0, -3.0], [2.0, 2.0], seed)
        sol, _ = po.optimize(lambda p: score(10.0 ** p[0], 10.0 ** p[1]))
        return {"C": float(10.0 ** sol[0]), "gamma": float(10.0 ** sol[1])}

    po = ParrotOptimizer(po_pop, po_iter, 2, [1e-3, 1e-3], [1e2, 1e2], seed)
    sol, _ = po.optimize(lambda p: score(p[0], p[1]))
    return {"C": float(sol[0]), "gamma": float(sol[1])}


def _match_subject_column(df):
    for c in df.columns:
        cl = str(c).strip().lower()
        for k in SUBJECT_NAME_KEYS:
            if cl == k or cl.startswith(k + "_") or cl.endswith("_" + k):
                return c
    return None


def load_dataset(path, sheet, subject_col=None, label_col=None, subject_regex=None,
                 drop_cols=None, filter_col=None, filter_value=None, class_order=None):
    if not os.path.exists(path):
        raise FileNotFoundError("Data file not found: %s" % os.path.basename(path))

    if sheet:
        try:
            df = pd.read_excel(path, sheet_name=sheet)
        except Exception:
            df = pd.read_excel(path, sheet_name=0)
    else:
        df = pd.read_excel(path, sheet_name=0)

    df.columns = [str(c).strip() for c in df.columns]
    print("[Data] shape: %s" % (df.shape,))

    if filter_col:
        if filter_col not in df.columns:
            raise ValueError("--filter-col '%s' not in columns: %s" % (filter_col, list(df.columns)))
        wanted = [v.strip() for v in str(filter_value).split(",")]
        mask = df[filter_col].astype(str).str.strip().isin(wanted)
        if not mask.any():
            raise ValueError("--filter-col %s has no values %s" % (filter_col, wanted))
        df = df.loc[mask].reset_index(drop=True)
        print("[Data] filtered by %s in %s, %d rows remaining" % (filter_col, wanted, len(df)))

    if label_col is None:
        label_col = df.columns[-1]
    if label_col not in df.columns:
        raise ValueError("Label column not found: %s" % label_col)

    if subject_col is not None and subject_col in df.columns:
        subj = df[subject_col].astype(str)
        used = subject_col
    else:
        cand = _match_subject_column(df)
        if cand is not None and cand != label_col:
            subj = df[cand].astype(str)
            used = cand
        elif subject_regex:
            col0 = df.columns[0]
            ext = df[col0].astype(str).str.extract(subject_regex, expand=False)
            if ext.isna().any():
                raise ValueError("Regex %s failed to extract subject ID from column '%s'" % (subject_regex, col0))
            subj = ext
            used = col0
        else:
            found = None
            for c in df.columns[:3]:
                if c == label_col:
                    continue
                vc = df[c].astype(str).value_counts()
                if 0 < len(vc) <= 60 and vc.min() >= 2:
                    found = c
                    break
            if found is None:
                raise ValueError(
                    "Cannot automatically identify subject column. Use --subject-col or --subject-regex, "
                    "e.g. \"([A-Za-z]+\\d+)\".")
            subj = df[found].astype(str)
            used = found

    subj = subj.fillna("NA").astype(str).str.strip()
    print("[Data] subject column: %s label column: %s" % (used, label_col))

    drop = set([used, label_col])
    if drop_cols:
        drop |= set([c.strip() for c in drop_cols if c.strip()])
    if filter_col:
        drop.add(filter_col)

    num = df.select_dtypes(include=[np.number])
    auto_drop = []
    for c in df.columns:
        if c in drop or c not in num.columns:
            continue
        cl = str(c).strip().lower()
        if cl in ID_COLUMN_NAMES or cl.endswith("_id") or cl.endswith("_index") or cl.endswith("_no"):
            auto_drop.append(c)
    if auto_drop:
        print("[Data] auto-excluded ID/index-like columns: %s" % auto_drop)
        drop |= set(auto_drop)

    feat_cols = [c for c in df.columns if c not in drop and c in num.columns]
    ignored = [c for c in df.columns if c not in drop and c not in num.columns]
    if ignored:
        print("[Data] non-numeric columns ignored: %s" % ignored)

    X = df[feat_cols].astype(float).values
    X[~np.isfinite(X)] = np.nan
    keep = ~np.all(np.isnan(X), axis=0)
    for j in range(X.shape[1]):
        if np.nanstd(X[:, j]) == 0:
            keep[j] = False
    if not keep.all():
        print("[Data] dropped zero-variance/all-missing features: %s"
              % [feat_cols[j] for j in range(len(feat_cols)) if not keep[j]])
        feat_cols = [feat_cols[j] for j in range(len(feat_cols)) if keep[j]]
        X = X[:, keep]

    y_raw = df[label_col].values
    raw_vals = pd.unique(y_raw).tolist()
    if class_order:
        wanted = [v.strip() for v in str(class_order).split(",")]
        lookup = dict((str(v).strip(), v) for v in raw_vals)
        missing = [w for w in wanted if w not in lookup]
        if missing:
            raise ValueError("--class-order has %s not in labels; available: %s"
                             % (missing, sorted(lookup.keys())))
        if len(wanted) != len(raw_vals):
            raise ValueError("--class-order gives %d classes but data has %d classes"
                             % (len(wanted), len(raw_vals)))
        classes = [lookup[w] for w in wanted]
    else:
        classes = sorted(raw_vals, key=lambda v: str(v))

    mapping = dict((c, i) for i, c in enumerate(classes))
    y = np.array([mapping[v] for v in y_raw], dtype=int)

    print("[Data] feature count: %d, sample count: %d" % (X.shape[1], X.shape[0]))
    print("[Data] label mapping: %s" % mapping)
    print("[Data] label distribution: %s" % dict(zip(*np.unique(y, return_counts=True))))

    return {
        "X": X,
        "y": y,
        "subjects": subj.values,
        "feature_names": feat_cols,
        "class_names": [str(c) for c in classes],
    }


def detect_feature_groups(feature_names):
    groups = {"microstate": [], "power": [], "cgr": [], "other": []}
    for i, n in enumerate(feature_names):
        ln = str(n).lower()
        if any(k in ln for k in ["cgr", "dn", "zn", "rms", "rvf"]):
            groups["cgr"].append(i)
        elif any(k in ln for k in ["duration", "occurrence", "coverage",
                                   "ms1", "ms2", "ms3", "ms4", "ms5"]):
            groups["microstate"].append(i)
        elif any(k in ln for k in ["alpha", "beta", "theta", "ratio", "delta",
                                   "α", "β", "θ"]):
            groups["power"].append(i)
        else:
            groups["other"].append(i)
    return groups


def load_groups_file(path, feature_names):
    with open(path, "r", encoding="utf-8-sig") as f:
        mapping = json.load(f)
    name_to_idx = dict((n, i) for i, n in enumerate(feature_names))
    groups = {"microstate": [], "power": [], "cgr": [], "other": []}
    used = set()
    for k, lst in mapping.items():
        if k not in groups:
            groups[k] = []
        for n in lst:
            if n in name_to_idx and name_to_idx[n] not in used:
                groups[k].append(name_to_idx[n])
                used.add(name_to_idx[n])
            elif n not in name_to_idx:
                print("[Warning] column in --groups-file not found: %s" % n)
    groups["other"] = [i for i in range(len(feature_names)) if i not in used]
    return groups


def print_grouping(feature_names, groups):
    print("\n[Feature groups]")
    for k in ["microstate", "power", "cgr", "other"]:
        idx = groups.get(k, [])
        if k == "other" and not idx:
            continue
        print("  %-11s %2d: %s" % (k, len(idx),
                                   [feature_names[i] for i in idx][:6]
                                   + (["..."] if len(idx) > 6 else [])))
    if not groups.get("microstate"):
        print("  [Warning] no microstate features found")
    if not groups.get("cgr"):
        print("  [Warning] no CGR features found")
    if groups.get("other"):
        print("  [Note] features not assigned to three families (still used in All modeling): %s"
              % [feature_names[i] for i in groups["other"]])


def fold_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def run_cv(X, y, splits, spec, cfg, seed, groups_for_inner=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    preds = np.full(len(y), -1, dtype=int)

    for tr, te in splits:
        Xtr, ytr = X[tr], y[tr]

        if spec.tuner in ("po", "grid"):
            g = None if groups_for_inner is None else np.asarray(groups_for_inner)[tr]
            ls = spec.po_log_scale
            if ls is None:
                ls = bool(cfg.po_log_scale)
            params = tune_rbf(Xtr, ytr, g, spec, seed, cfg.po_pop, cfg.po_iter,
                              cfg.inner_splits, ls)
        else:
            params = dict(spec.fixed)

        fp = FoldPipeline(spec.use_sa, spec.n_select, seed).fit(Xtr, ytr)
        clf = build_classifier(params, seed)
        clf.fit(fp.transform(Xtr), ytr)
        try:
            preds[te] = clf.predict(fp.transform(X[te]))
        except Exception:
            vals, cnts = np.unique(ytr, return_counts=True)
            preds[te] = int(vals[np.argmax(cnts)])
    return preds


def run_config(X, y, subj, spec, cfg):
    splits = make_loso_folds(subj)
    uniq = np.unique(subj)
    frames = []
    preds0 = None

    for si in range(cfg.seeds):
        seed = cfg.base_seed + si
        preds = run_cv(X, y, splits, spec, cfg, seed, subj)
        rows = []
        for s in uniq:
            m = subj == s
            rows.append(fold_metrics(y[m], preds[m]))
        frames.append(pd.DataFrame(rows, index=uniq))
        if si == 0:
            preds0 = preds

    per_subject = pd.concat(frames).groupby(level=0).mean()
    per_subject.index.name = "subject"
    return per_subject, preds0


def _rank_biserial(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 0.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / (n * (n + 1) / 2.0))


def paired_vs_reference(per_subject_df, reference):
    try:
        from scipy.stats import wilcoxon
        has = True
    except Exception:
        has = False

    rows = []
    for col in per_subject_df.columns:
        if col == reference:
            rows.append({"config": col, "alpha": 0.0, "p_raw": np.nan,
                         "p_holm": np.nan, "effect_r": 0.0, "sig": ""})
            continue
        a = per_subject_df[reference].values.astype(float)
        b = per_subject_df[col].values.astype(float)
        ok = np.isfinite(a) & np.isfinite(b)
        a, b = a[ok], b[ok]
        p = np.nan
        if has and len(a) >= 5:
            try:
                p = 1.0 if np.allclose(a, b) else float(wilcoxon(a, b)[1])
            except Exception:
                p = np.nan
        rows.append({"config": col, "alpha": float(np.mean(b) - np.mean(a)),
                     "p_raw": p, "p_holm": np.nan,
                     "effect_r": _rank_biserial(b, a), "sig": ""})

    df = pd.DataFrame(rows)
    mask = df["p_raw"].notna() & (df["config"] != reference)
    if mask.any():
        idx = np.where(mask.values)[0]
        pv = df.loc[idx, "p_raw"].values
        order = np.argsort(pv)
        m = len(pv)
        adj = np.empty(m)
        running = 0.0
        for rank, k in enumerate(order):
            val = min(1.0, pv[k] * (m - rank))
            running = max(running, val)
            adj[k] = running
        df.loc[idx, "p_holm"] = adj
        for i in idx:
            ph = df.loc[i, "p_holm"]
            if ph == ph:
                df.loc[i, "sig"] = ("***" if ph < 0.001 else ("**" if ph < 0.01
                                    else ("*" if ph < 0.05 else "n.s.")))
    return df


def significance(results, ref_label):
    wide = dict((r["label"], r["per_subject"]) for r in results)
    out = []
    for key, name in METRICS:
        df = pd.DataFrame(dict((k, v[key]) for k, v in wide.items()))
        if ref_label not in df.columns:
            continue
        st = paired_vs_reference(df, ref_label)
        st = st[st["config"] != ref_label].copy()
        st["metric"] = name
        out.append(st[["metric", "config", "alpha", "p_raw", "p_holm", "effect_r", "sig"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def make_table(results, first_col):
    rows = []
    for r in results:
        df = r["per_subject"]
        row = {first_col: r["label"], "#Features": r["n_features"]}
        for key, name in METRICS:
            row[name + " (%)"] = "%6.2f ± %5.2f" % (df[key].mean() * 100,
                                                   df[key].std(ddof=1) * 100)
        rows.append(row)
    return pd.DataFrame(rows)


def make_long(results, experiment):
    rows = []
    for r in results:
        for key, name in METRICS:
            v = r["per_subject"][key].values * 100
            rows.append({"experiment": experiment, "config": r["label"], "metric": name,
                         "mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                         "n_subjects": int(len(v))})
    return pd.DataFrame(rows)


def esc(s):
    return (str(s).replace("\\", "/").replace("±", r"$\pm$")
            .replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("#", r"\#"))


def save_table(df, out_dir, name, caption, label):
    df.to_csv(os.path.join(out_dir, name + ".csv"), index=False, encoding="utf-8-sig")

    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\caption{%s}" % caption,
             r"\label{%s}" % label,
             r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}",
             r"\toprule", " & ".join([esc(c) for c in cols]) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join([esc(row[c]) for c in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(os.path.join(out_dir, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def plot_results(results, title, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    labels = [r["short"] for r in results]
    x = np.arange(len(labels))
    for ax, (key, name) in zip(axes.ravel(), METRICS):
        means = [r["per_subject"][key].mean() * 100 for r in results]
        sds = [r["per_subject"][key].std(ddof=1) * 100 for r in results]
        bars = ax.bar(x, means, yerr=sds, capsize=4, color="#6f9f6f",
                      edgecolor="#3d5c3d", linewidth=0.8)
        ax.axhline(CHANCE, ls="--", lw=1, color="#999999")
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 3, "%.1f" % m,
                    ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_ylabel("%")
        ax.set_title(name)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_parser():
    p = argparse.ArgumentParser(
        description="LOSO ablation: feature sets and modules (self-contained)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default=DEFAULT_DATA,
                   help="Excel data file (default = data/micro1.xlsx)")
    p.add_argument("--sheet", default=DEFAULT_SHEET,
                   help="Worksheet name; default reads first worksheet")
    p.add_argument("--first-sheet", action="store_true",
                   help="Ignore --sheet and read first worksheet")
    p.add_argument("--out", default=None,
                   help="Output root directory; default = loso_ablation_sn under data file directory")

    p.add_argument("--subject-col", default=None)
    p.add_argument("--label-col", default=None)
    p.add_argument("--subject-regex", default=None)
    p.add_argument("--drop-cols", default=None)
    p.add_argument("--groups-file", default=None)
    p.add_argument("--filter-col", default=None)
    p.add_argument("--filter-value", default=None)
    p.add_argument("--class-order", default=None)
    p.add_argument("--subject-norm", choices=["per-subject", "none"], default="per-subject",
                   help="Per-subject standardization: per-subject = z-score each subject separately (no labels used)")

    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--base-seed", type=int, default=42)
    p.add_argument("--po-pop", type=int, default=8)
    p.add_argument("--po-iter", type=int, default=15)
    p.add_argument("--po-scale", choices=["log", "linear"], default="log")
    p.add_argument("--inner-splits", type=int, default=5)
    p.add_argument("--n-select", type=int, default=20)
    p.add_argument("--feature-model", choices=["proposed", "baseline", "both"],
                   default="proposed")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    for name in ["SimHei", "Microsoft YaHei", "DejaVu Sans"]:
        plt.rcParams["font.sans-serif"] = [name]
        break
    plt.rcParams["axes.unicode_minus"] = False

    args.po_log_scale = (args.po_scale == "log")

    if not args.out:
        args.out = os.path.join(os.path.dirname(os.path.abspath(args.data)),
                                "loso_ablation_sn")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, "ablation_" + stamp)
    fig_dir = os.path.join(out_dir, "figures")
    for d in [out_dir, fig_dir]:
        if not os.path.isdir(d):
            os.makedirs(d)

    print("=" * 72)
    print("LOSO ablation | %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("=" * 72)
    print("Data file: %s" % os.path.basename(args.data))

    data = load_dataset(
        args.data, "" if args.first_sheet else args.sheet,
        args.subject_col, args.label_col, args.subject_regex,
        drop_cols=args.drop_cols.split(",") if args.drop_cols else None,
        filter_col=args.filter_col, filter_value=args.filter_value,
        class_order=args.class_order)

    X, y, subj = data["X"], data["y"], data["subjects"]

    uniq_subj = sorted({str(s) for s in np.unique(subj)})
    subject_map = {s: "sub-%03d" % (i + 1) for i, s in enumerate(uniq_subj)}
    subj = np.array([subject_map[str(s)] for s in subj])
    data["subjects"] = subj

    if args.groups_file:
        groups = load_groups_file(args.groups_file, data["feature_names"])
    else:
        groups = detect_feature_groups(data["feature_names"])
    print_grouping(data["feature_names"], groups)

    if args.subject_norm == "per-subject":
        X = apply_subject_norm(X, subj)
        print("[Preprocessing] per-subject standardization: z-score each subject separately (no labels used)")

    ms, pw, cg = groups["microstate"], groups["power"], groups["cgr"]
    all_idx = ms + pw + cg + groups["other"]

    n_subj = len(np.unique(subj))
    print("\n[Design check] subjects %d, samples %d, features %d" % (n_subj, len(y), X.shape[1]))
    print("[Design check] LOSO %d folds, chance = 33.33%%" % n_subj)

    t0 = time.time()

    print("\n" + "=" * 72)
    print("Experiment 1 feature ablation (LOSO)")
    print("=" * 72)

    feature_sets = [
        ("MS", "MS", ms),
        ("MS+Power", "MS+Power", ms + pw),
        ("MS+CGR", "MS+CGR", ms + cg),
        ("MS+Power+CGR", "MS+Power+CGR", ms + pw + cg),
    ]
    feature_sets = [f for f in feature_sets if len(f[2]) > 0]

    po_kw = dict(use_sa=True, tuner="po", n_select=args.n_select, po_log_scale=args.po_log_scale)
    base_kw = dict(use_sa=False, tuner="fixed", n_select=0,
                   fixed={"C": 1.0, "gamma": "scale"})

    if args.feature_model == "proposed":
        variants = [("SA-PO-SVM", po_kw)]
    elif args.feature_model == "baseline":
        variants = [("SVM", base_kw)]
    else:
        variants = [("SVM", base_kw), ("SA-PO-SVM", po_kw)]

    res_feat = []
    for label, short, idx in feature_sets:
        for model_name, kw in variants:
            if args.feature_model == "both":
                lab, sh = "%s | %s" % (label, model_name), "%s\n%s" % (short, model_name)
            else:
                lab, sh = label, short
            print("  -> %-24s (%d features, %d seeds)" % (lab, len(idx), args.seeds))
            per, preds = run_config(X[:, idx], y, subj,
                                    ModelSpec(name=lab, **kw), args)
            res_feat.append({"label": lab, "short": sh, "n_features": len(idx),
                             "per_subject": per, "preds": preds})
            print("     Accuracy = %.2f ± %.2f"
                  % (per["accuracy"].mean() * 100, per["accuracy"].std(ddof=1) * 100))

    tbl = make_table(res_feat, "Feature set")
    save_table(tbl, out_dir, "table_feature_ablation",
               "Feature-set ablation under leave-one-subject-out validation",
               "tab:ablation_feature")
    print("\n" + tbl.to_string(index=False))

    significance(res_feat, res_feat[0]["label"]).to_csv(
        os.path.join(out_dir, "stats_feature_ablation.csv"), index=False, encoding="utf-8-sig")
    pd.concat([r["per_subject"] for r in res_feat],
              keys=[r["label"] for r in res_feat]).to_csv(
        os.path.join(out_dir, "per_subject_feature.csv"), encoding="utf-8-sig")
    plot_results(res_feat, "Feature-set ablation (LOSO, %d folds)" % n_subj,
                 os.path.join(fig_dir, "feature_ablation.png"))

    print("\n" + "=" * 72)
    print("Experiment 2 module ablation (LOSO, all features)")
    print("=" * 72)

    module_specs = [
        ("Baseline", "Baseline", base_kw),
        ("+A", "+A", dict(use_sa=True, tuner="fixed",
                          fixed={"C": 1.0, "gamma": "scale"}, n_select=args.n_select)),
        ("+B", "+B", dict(use_sa=False, tuner="po",
                          po_log_scale=args.po_log_scale, n_select=0)),
        ("+A+B", "+A+B", po_kw),
    ]

    res_mod = []
    for label, short, kw in module_specs:
        print("  -> %-24s (%d features, %d seeds)" % (label, len(all_idx), args.seeds))
        per, preds = run_config(X[:, all_idx], y, subj,
                                ModelSpec(name=label, **kw), args)
        res_mod.append({"label": label, "short": short, "n_features": len(all_idx),
                        "per_subject": per, "preds": preds})
        print("     Accuracy = %.2f ± %.2f"
              % (per["accuracy"].mean() * 100, per["accuracy"].std(ddof=1) * 100))

    tbl = make_table(res_mod, "Configuration")
    save_table(tbl, out_dir, "table_module_ablation",
               "Module ablation under leave-one-subject-out validation "
               "(A = statistical attention, B = Parrot optimizer)",
               "tab:ablation_module")
    print("\n" + tbl.to_string(index=False))

    significance(res_mod, "Baseline").to_csv(
        os.path.join(out_dir, "stats_module_ablation.csv"), index=False, encoding="utf-8-sig")
    pd.concat([r["per_subject"] for r in res_mod],
              keys=[r["label"] for r in res_mod]).to_csv(
        os.path.join(out_dir, "per_subject_module.csv"), encoding="utf-8-sig")
    plot_results(res_mod, "Module ablation (LOSO, %d folds)" % n_subj,
                 os.path.join(fig_dir, "module_ablation.png"))

    labels = list(range(len(data["class_names"])))
    cm = confusion_matrix(y, res_mod[-1]["preds"], labels=labels)
    plt.figure(figsize=(5, 4.2))
    plt.imshow(cm, cmap="Greens")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=12,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xticks(labels, data["class_names"])
    plt.yticks(labels, data["class_names"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix: +A+B (seed 0)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "confusion_AB.png"), dpi=300, bbox_inches="tight")
    plt.close()

    safe_args = dict(vars(args))
    for k in ("data", "out", "groups_file"):
        if safe_args.get(k):
            safe_args[k] = os.path.basename(os.path.normpath(safe_args[k]))

    with open(os.path.join(out_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(safe_args, f, ensure_ascii=False, indent=2)

    pd.concat([make_long(res_feat, "feature"), make_long(res_mod, "module")],
              ignore_index=True).to_csv(os.path.join(out_dir, "metrics_long.csv"),
                                        index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("Done, elapsed %.1f s" % (time.time() - t0))
    print("Result directory: %s" % os.path.basename(out_dir))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)