"""Shared data, training and evaluation code for the clinical-encoder comparison.

Every method uses this file, so the cohort, splits and metrics are identical.
Endpoint: overall survival (days from diagnosis to death, or to last contact).
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sksurv.compare import compare_survival
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc, integrated_brier_score)
from sksurv.util import Surv

PID = "cases.submitter_id"
SPLIT_SEED = 2026
N_FOLDS = 5

# MMsurv's five breast-cancer features, and our extended set.
# Menopause status is built below but NOT used: patients with it missing died far more often
# (36% vs 13%) and came mostly from two hospitals, so models learned the hospital, not biology.
FEATURE_SETS = {
    "mmsurv5": dict(num=["age", "ln_tested"], cat=["T", "N", "M"]),
    "extended": dict(num=["age", "ln_tested", "ln_positive"],
                     cat=["T", "N", "M", "ER", "PR", "HER2", "histology"]),
}


# ---------------------------------------------------------------- cohort
def read(data_dir, name):
    # GDC writes missing values as '--
    return pd.read_csv(os.path.join(data_dir, name + ".tsv"), sep="\t", dtype=str,
                       na_values=["'--"], keep_default_na=False)


def _ihc(results):
    """One receptor result per patient; conflicting results become Unknown."""
    r = set(results) & {"Positive", "Negative"}
    return r.pop() if len(r) == 1 else "Unknown"


def build_cohort(data_dir, verbose=True):
    c, f, p = (read(data_dir, n) for n in ("clinical", "follow_up", "pathology_detail"))
    pts = c.drop_duplicates(PID).set_index(PID)
    steps = [("All patients", len(pts))]

    # clinical.tsv has one row per TREATMENT: keep only the primary tumour, one row each
    prim = c[(c["diagnoses.classification_of_tumor"] == "primary")
             & (c["diagnoses.diagnosis_is_primary_disease"] == "true")]
    prim = prim.drop_duplicates(PID).set_index(PID)
    df = pd.DataFrame(index=prim.index)
    steps.append(("Has a primary breast tumour record", len(df)))

    # --- endpoint
    df["event"] = (pts["demographic.vital_status"].reindex(df.index) == "Dead").astype(int)
    death = pd.to_numeric(pts["demographic.days_to_death"]).reindex(df.index)
    last = pd.to_numeric(f["follow_ups.days_to_follow_up"]).groupby(f[PID]).max().reindex(df.index)
    df["time"] = np.where(df.event == 1, death, last)
    df = df[df.time.notna()]
    steps.append(("Known survival time", len(df)))
    df = df[df.time > 0].copy()
    steps.append(("Survival time above 0 days", len(df)))

    # --- features known at diagnosis / primary surgery
    prim, pts = prim.reindex(df.index), pts.reindex(df.index)
    df["age"] = pd.to_numeric(pts["demographic.age_at_index"])
    df["T"] = prim["diagnoses.ajcc_pathologic_t"].str.extract(r"(T[1-4])")[0].fillna("Unknown")
    df["N"] = prim["diagnoses.ajcc_pathologic_n"].str.extract(r"(N[0-3])")[0].fillna("Unknown")
    df["M"] = prim["diagnoses.ajcc_pathologic_m"].replace({"cM0 (i+)": "M0", "MX": "Unknown"}).fillna("Unknown")
    d = prim["diagnoses.primary_diagnosis"].fillna("")
    df["histology"] = np.select(
        [d.eq("Infiltrating duct carcinoma, NOS"), d.eq("Lobular carcinoma, NOS")],
        ["Ductal", "Lobular"], "Other/mixed")

    path = p.drop_duplicates(PID).set_index(PID).reindex(df.index)
    df["ln_positive"] = pd.to_numeric(path["pathology_details.lymph_nodes_positive"])
    df["ln_tested"] = pd.to_numeric(path["pathology_details.lymph_nodes_tested"])

    g, r, m = (f["molecular_tests." + x] for x in ("gene_symbol", "test_result", "molecular_analysis_method"))
    for name, gene in (("ER", "ESR1"), ("PR", "PGR")):
        df[name] = r[g == gene].groupby(f[PID]).agg(_ihc).reindex(df.index).fillna("Unknown")
    # HER2: FISH settles the call when available, otherwise IHC
    fish = r[(g == "ERBB2") & (m == "FISH")].groupby(f[PID]).agg(_ihc).reindex(df.index)
    ihc = r[(g == "ERBB2") & (m == "IHC")].groupby(f[PID]).agg(_ihc).reindex(df.index)
    df["HER2"] = fish.where(fish.isin(["Positive", "Negative"]), ihc).fillna("Unknown")

    k = "other_clinical_attributes.menopause_status"
    df["menopause"] = f[f[k].notna()].groupby(PID)[k].first().reindex(df.index).fillna("Unknown")

    df = df.sort_index()
    if verbose:
        for s, n in steps:
            print(f"{n:5d}  {s}")
        print(f"Deaths: {df.event.sum()} ({df.event.mean():.1%}), "
              f"median follow-up of survivors: {df.time[df.event == 0].median() / 365.25:.1f} years")
    return df


def get_splits(df, path):
    """Held-out test (20%) + 5 CV folds, saved so every method and modality reuses them."""
    if os.path.exists(path):
        s = pd.read_csv(path).set_index(PID)["split"].reindex(df.index)
        assert s.notna().all(), "split file does not match this cohort"
        return s
    # stratify on event and on short/long time within each event group
    strat = df.event.astype(str) + (df.time > df.groupby("event").time.transform("median")).astype(str)
    dev, test = train_test_split(df.index, test_size=0.2, stratify=strat, random_state=SPLIT_SEED)
    s = pd.Series("test", index=df.index, name="split")
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, va) in enumerate(skf.split(dev, strat[dev])):
        s[dev[va]] = f"fold{k}"
    s.rename_axis(PID).reset_index().to_csv(path, index=False)
    return s


def site_split(df, split):
    """Same test set, but development folds never share a hospital (tissue source site)."""
    s, dev = split.copy(), df[split != "test"]
    folds = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, va) in enumerate(folds.split(dev, dev.event, dev.index.str[5:7])):
        s[dev.index[va]] = f"fold{k}"
    return s


class Prep:
    """Scaling, imputation and category lists, learned from TRAINING patients only.

    Missing values get the training median / most common category, with no "missing" flag:
    missingness in TCGA tracks the hospital and would act as a shortcut to the outcome.
    """

    def __init__(self, train, fs):
        self.num, self.cat = fs["num"], fs["cat"]
        x = self._raw(train)
        self.med = x.median()
        self.lo, self.hi = x.min(), x.max()          # min-max, as in MMsurv
        known = {c: train.loc[train[c] != "Unknown", c] for c in self.cat}
        self.levels = {c: sorted(set(v)) for c, v in known.items()}
        self.mode = {c: self.levels[c].index(v.mode()[0]) for c, v in known.items()}

    def _raw(self, df):
        x = df[self.num].astype(float).copy()
        for c in x:
            if c.startswith("ln_"):
                x[c] = np.log1p(x[c])                # node counts are very skewed
        return x

    def __call__(self, df):
        x = self._raw(df)
        num = ((x.fillna(self.med) - self.lo) / (self.hi - self.lo)).clip(0, 1).to_numpy()
        cat = np.stack([[self.levels[c].index(v) if v in self.levels[c] else self.mode[c] for v in df[c]]
                        for c in self.cat], 1)
        return num.astype(np.float32), cat.astype(np.int64)

    def onehot(self, df):
        num, cat = self(df)
        return np.hstack([num] + [np.eye(len(self.levels[c]))[cat[:, i]][:, 1:]
                                  for i, c in enumerate(self.cat)]).astype(np.float32)


# ---------------------------------------------------------------- training
def cox_loss(risk, time, event):
    """Negative Cox partial log-likelihood (Breslow ties), averaged per death."""
    o = torch.argsort(time, descending=True)
    r, t, e = risk[o], time[o], event[o]
    lcs = torch.logcumsumexp(r, 0)
    # tied times share the full risk set
    last = torch.searchsorted(-t, -t, right=True) - 1
    return -((r - lcs[last]) * e).sum() / e.sum().clamp(min=1)


def fit_net(make_net, tr, seed, lr=3e-3, wd=0.1, max_epochs=800, patience=80):
    """Pick the epoch count on an inner 20% of the training patients, then refit on all of them.

    Deaths are scarce, so the refit matters: it returns the inner 20% to training.
    tr = (num, cat, time, event). The outer validation fold is never seen here.
    """
    torch.manual_seed(seed)
    num, cat, t, e = (torch.as_tensor(np.array(a)) for a in tr)
    t, e = t.float(), e.float()
    a, b = train_test_split(np.arange(len(t)), test_size=0.2, stratify=e.numpy(), random_state=seed)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    best, n_epochs, wait, hist = np.inf, 1, 0, []
    for ep in range(max_epochs):
        net.train()
        loss = cox_loss(net(num[a], cat[a]), t[a], e[a])
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            tl = cox_loss(net(num[a], cat[a]), t[a], e[a]).item()
            vl = cox_loss(net(num[b], cat[b]), t[b], e[b]).item()
        hist.append((tl, vl))
        if vl < best - 1e-4:
            best, n_epochs, wait = vl, ep + 1, 0
        else:
            wait += 1
            if wait >= patience:
                break
    torch.manual_seed(seed)
    net = make_net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    net.train()
    for _ in range(n_epochs):
        loss = cox_loss(net(num, cat), t, e)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    net.eval()
    return net, np.array(hist)


@torch.no_grad()
def predict(net, num, cat):
    return net(torch.as_tensor(num), torch.as_tensor(cat)).numpy()


# ---------------------------------------------------------------- evaluation
def cindex(df, risk):
    return concordance_index_censored(df.event.astype(bool), df.time, risk)[0]


def surv(df):
    return Surv.from_arrays(df.event.astype(bool), df.time)


def run_cv(df, split, fs, fit_predict, seeds):
    """fit_predict(train_df, [dfs], fs, seed) -> [risk arrays]. Risks are z-scored on the training fold.

    Returns out-of-fold risk, per-fold train/validation C-index, and the mean test-set risk
    (computed but not scored here, so model choice never touches the test labels).
    """
    dev, test = df[split != "test"], df[split == "test"]
    oof = pd.Series(0.0, index=dev.index)
    test_risk, rows = np.zeros(len(test)), []
    for k in range(N_FOLDS):
        va = dev[split[dev.index] == f"fold{k}"]
        tr = dev.drop(va.index)
        R = [np.zeros(len(x)) for x in (tr, va, test)]
        for s in seeds:
            out = fit_predict(tr, [tr, va, test], fs, s)
            mu, sd = out[0].mean(), out[0].std() + 1e-8
            R = [a + (b - mu) / sd / len(seeds) for a, b in zip(R, out)]
        oof[va.index] = R[1]
        test_risk += R[2] / N_FOLDS
        rows.append(dict(fold=k, train=cindex(tr, R[0]), val=cindex(va, R[1])))
    return dict(oof=oof, test_risk=pd.Series(test_risk, index=test.index), folds=pd.DataFrame(rows))


def evaluate(df, split, res, years=(1, 3, 5), n_boot=1000):
    """Full metric set on the held-out test patients. Call once per finished method."""
    dev, test = df[split != "test"], df[split == "test"]
    risk = res["test_risk"].to_numpy()
    times = np.array(years) * 365.25
    out = dict(cv_c=res["folds"].val.mean(), cv_sd=res["folds"].val.std(),
               train_c=res["folds"].train.mean(), oof_c=cindex(dev, res["oof"]),
               test_c=cindex(test, risk), n_test=len(test), deaths_test=int(test.event.sum()))
    rng = np.random.default_rng(0)
    b = []
    while len(b) < n_boot:
        i = rng.integers(0, len(test), len(test))
        if test.event.iloc[i].sum() > 1:
            b.append(cindex(test.iloc[i], risk[i]))
    out["test_c_lo"], out["test_c_hi"] = np.percentile(b, [2.5, 97.5])
    out["uno_c_5y"] = concordance_index_ipcw(surv(dev), surv(test), risk, tau=times[-1])[0]
    auc, mean_auc = cumulative_dynamic_auc(surv(dev), surv(test), risk, times)
    out.update({f"auc_{y}y": a for y, a in zip(years, auc)})
    # Calibrate risk -> survival probability on out-of-fold development risks
    cal = CoxPHSurvivalAnalysis().fit(res["oof"].to_numpy()[:, None], surv(dev))
    grid = np.linspace(times[0], times[-1], 50)
    prob = np.stack([fn(grid) for fn in cal.predict_survival_function(risk[:, None])])
    out["ibs_1_5y"] = integrated_brier_score(surv(dev), surv(test), prob, grid)
    base = CoxPHSurvivalAnalysis().fit(np.random.default_rng(0).normal(size=(len(dev), 1)) * 1e-6, surv(dev))
    ref = np.stack([fn(grid) for fn in base.predict_survival_function(np.zeros((len(test), 1)))])
    out["ibs_no_model"] = integrated_brier_score(surv(dev), surv(test), ref, grid)
    # Risk groups: cut-off comes from development patients, not from the test set
    hi = risk > res["oof"].median()
    out["n_high"], out["n_low"] = int(hi.sum()), int((~hi).sum())
    out["logrank_p"] = compare_survival(surv(test), hi)[1]
    return out, hi
