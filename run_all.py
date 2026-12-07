import matplotlib; matplotlib.use('Agg')
def display(x):
    print(x.to_string() if hasattr(x,'to_string') else x)
import matplotlib.pyplot as plt; plt.show=lambda *a,**k: None

import seaborn as sns
# ===== CELL 1 =====
print('>>> cell 1', flush=True)
import os
os.makedirs("data", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)
os.makedirs("eda", exist_ok=True)
print("Workspace ready.")

# ===== CELL 6 =====
print('>>> cell 6', flush=True)
import json
import re
import glob
import random
import string
import pandas as pd
from sklearn.model_selection import train_test_split

random.seed(42)

_punct_re = re.compile(f"[{re.escape(string.punctuation)}]")

def clean_text(t: str) -> str:
    t = t.lower().strip()
    t = re.sub(r"\s+", " ", t)
    t = _punct_re.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

# ===== CELL 7 =====
print('>>> cell 7', flush=True)
def extract_dialogue_shards(files):
    """Shared extractor for MultiWOZ 2.2 and SGD - both use the same
    turns -> frames -> state.active_intent schema."""
    rows = []
    for fp in files:
        dialogues = json.load(open(fp))
        for dlg in dialogues:
            did = dlg["dialogue_id"]
            prev_intent = None
            turn_idx = 0
            for turn in dlg["turns"]:
                if turn["speaker"] != "USER":
                    continue
                curr_intent = None
                for frame in turn.get("frames", []):
                    st = frame.get("state", {})
                    ai = st.get("active_intent")
                    if ai and ai != "NONE":
                        curr_intent = ai
                        break
                utt = clean_text(turn["utterance"])
                if curr_intent is None or not utt:
                    continue
                if prev_intent is not None:
                    rows.append({
                        "dialogue_id": did, "turn_idx": turn_idx, "message": utt,
                        "prev_intent": prev_intent, "curr_intent": curr_intent,
                        "drift_label": int(curr_intent != prev_intent),
                    })
                prev_intent = curr_intent
                turn_idx += 1
    return rows

mwoz_files = sorted(glob.glob("data/mwoz_train_*.json"))
sgd_files = sorted(glob.glob("data/sgd_train_*.json"))

mwoz_rows = extract_dialogue_shards(mwoz_files)
for r in mwoz_rows: r["source"] = "multiwoz"
sgd_rows = extract_dialogue_shards(sgd_files)
for r in sgd_rows: r["source"] = "sgd"

print(f"MultiWOZ 2.2: {len(mwoz_files)} shard(s) -> {len(mwoz_rows)} sequential turn-pairs")
print(f"SGD:          {len(sgd_files)} shard(s) -> {len(sgd_rows)} sequential turn-pairs")

natural_df = pd.DataFrame(mwoz_rows + sgd_rows)
natural_df.to_csv("data/processed/natural_sequences.csv", index=False)
natural_df.head()

# ===== CELL 8 =====
print('>>> cell 8', flush=True)
def load_clinc150(fp):
    d = json.load(open(fp))
    pairs = d["train"] + d.get("val", []) + d["test"]
    by_intent = {}
    for utt, intent in pairs:
        if intent == "oos":
            continue
        by_intent.setdefault(intent, []).append(clean_text(utt))
    return by_intent

def load_banking77(train_fp, test_fp):
    df = pd.concat([pd.read_csv(train_fp), pd.read_csv(test_fp)])
    by_intent = {}
    for _, r in df.iterrows():
        by_intent.setdefault(r["category"], []).append(clean_text(r["text"]))
    return by_intent

def stitch_synthetic(by_intent, source_name, n_conversations=1500, turns_per_conv=6, drift_ratio=0.5):
    intents = list(by_intent.keys())
    rows = []
    for c in range(n_conversations):
        did = f"{source_name}_synth_{c:05d}"
        prev_intent = random.choice(intents)
        used = set()
        for t in range(turns_per_conv):
            drift = random.random() < drift_ratio
            curr_intent = random.choice([i for i in intents if i != prev_intent]) if drift else prev_intent
            pool = [u for u in by_intent[curr_intent] if u not in used] or by_intent[curr_intent]
            utt = random.choice(pool)
            used.add(utt)
            if t > 0:
                rows.append({
                    "dialogue_id": did, "turn_idx": t, "message": utt,
                    "prev_intent": prev_intent, "curr_intent": curr_intent,
                    "drift_label": int(curr_intent != prev_intent), "source": source_name,
                })
            prev_intent = curr_intent
    return rows

clinc_by_intent = load_clinc150("data/clinc150_full.json")
bank_by_intent = load_banking77("data/banking77_train.csv", "data/banking77_test.csv")
print(f"CLINC150 intents pool: {len(clinc_by_intent)}  |  Banking77 intents pool: {len(bank_by_intent)}")

clinc_rows = stitch_synthetic(clinc_by_intent, "clinc150")
bank_rows = stitch_synthetic(bank_by_intent, "banking77")
synthetic_df = pd.DataFrame(clinc_rows + bank_rows)
synthetic_df.to_csv("data/processed/synthetic_sequences.csv", index=False)
print(f"Synthetic sequential pairs: {len(synthetic_df)}")
synthetic_df.head()

# ===== CELL 9 =====
print('>>> cell 9', flush=True)
all_df = pd.concat([natural_df, synthetic_df], ignore_index=True).dropna(subset=["message"]).reset_index(drop=True)
all_df.to_csv("data/processed/all_sequences.csv", index=False)

train_df, temp_df = train_test_split(all_df, test_size=0.30, random_state=42, stratify=all_df["drift_label"])
val_df, test_df = train_test_split(temp_df, test_size=0.50, random_state=42, stratify=temp_df["drift_label"])
train_df.to_csv("data/processed/train.csv", index=False)
val_df.to_csv("data/processed/val.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print(f"Total sequential tuples: {len(all_df)}")
print(f"  Natural:   {len(natural_df)}  ({len(natural_df)/len(all_df)*100:.1f}%)")
print(f"  Synthetic: {len(synthetic_df)}  ({len(synthetic_df)/len(all_df)*100:.1f}%)")
print(f"  Overall drift rate: {all_df['drift_label'].mean()*100:.1f}%")
print(f"  Train/Val/Test sizes: {len(train_df)}/{len(val_df)}/{len(test_df)}")

# ===== CELL 13 =====
print('>>> cell 13', flush=True)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, src in zip(axes.flat, ["multiwoz", "sgd", "clinc150", "banking77"]):
    sub = all_df[all_df["source"] == src]
    counts = sub["curr_intent"].value_counts().head(15)
    sns.barplot(x=counts.values, y=counts.index, ax=ax, color="#4C72B0")
    ax.set_title(f"{src} - top 15 intents by frequency (n={len(sub)})")
    ax.set_xlabel("count")
plt.tight_layout()
plt.savefig("eda/01_intent_distribution.png", dpi=140)
plt.show()

# ===== CELL 15 =====
print('>>> cell 15', flush=True)
drift_by_source = natural_df.groupby("source")["drift_label"].mean() * 100
print("Natural drift rate by source (%):")
print(drift_by_source)

fig, ax = plt.subplots(figsize=(6, 4))
drift_by_source.plot(kind="bar", ax=ax, color=["#55A868", "#C44E52"])
ax.set_ylabel("% of turns that are drift transitions")
ax.set_title("Natural drift frequency: MultiWOZ vs SGD")
for i, v in enumerate(drift_by_source.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center")
plt.tight_layout()
plt.savefig("eda/02_natural_drift_rate.png", dpi=140)
plt.show()

# ===== CELL 17 =====
print('>>> cell 17', flush=True)
pos_drift = (natural_df[natural_df["turn_idx"] <= 12]
             .groupby("turn_idx")["drift_label"].agg(["mean", "count"]).reset_index())

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(pos_drift["turn_idx"], pos_drift["mean"] * 100, marker="o", color="#C44E52", label="Drift rate (%)")
ax1.set_xlabel("Turn position in conversation")
ax1.set_ylabel("Drift rate (%)", color="#C44E52")
ax2 = ax1.twinx()
ax2.bar(pos_drift["turn_idx"], pos_drift["count"], alpha=0.25, color="#4C72B0", label="Sample count")
ax2.set_ylabel("Sample count", color="#4C72B0")
ax1.set_title("Drift rate vs. turn position (natural dialogues)")
plt.tight_layout()
plt.savefig("eda/03_turn_position_vs_drift.png", dpi=140)
plt.show()

# ===== CELL 19 =====
print('>>> cell 19', flush=True)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

sample = all_df[all_df["source"] == "banking77"].sample(n=min(2000, (all_df["source"] == "banking77").sum()), random_state=42)
top_intents = sample["curr_intent"].value_counts().head(8).index
sub = sample[sample["curr_intent"].isin(top_intents)]

vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
X = vec.fit_transform(sub["message"])
X2 = TruncatedSVD(n_components=2, random_state=42).fit_transform(X)

fig, ax = plt.subplots(figsize=(9, 7))
palette = sns.color_palette("tab10", n_colors=len(top_intents))
for color, intent in zip(palette, top_intents):
    mask = sub["curr_intent"].values == intent
    ax.scatter(X2[mask, 0], X2[mask, 1], s=14, alpha=0.6, label=intent, color=color)
ax.set_title("TF-IDF+SVD embedding space, colored by intent\n(Banking77 subset, top-8 intents)")
ax.legend(fontsize=7, loc="best", markerscale=2)
plt.tight_layout()
plt.savefig("eda/04_embedding_space_by_intent.png", dpi=140)
plt.show()

# ===== CELL 21 =====
print('>>> cell 21', flush=True)
bank_drift = all_df[(all_df["source"] == "banking77") & (all_df["drift_label"] == 1)]
top_pairs = bank_drift.groupby(["prev_intent", "curr_intent"]).size().reset_index(name="n").sort_values("n", ascending=False)
top_intents_conf = pd.Index(pd.concat([top_pairs["prev_intent"], top_pairs["curr_intent"]]).value_counts().head(10).index)

mat = (bank_drift[bank_drift["prev_intent"].isin(top_intents_conf) & bank_drift["curr_intent"].isin(top_intents_conf)]
       .groupby(["prev_intent", "curr_intent"]).size().unstack(fill_value=0)
       .reindex(index=top_intents_conf, columns=top_intents_conf, fill_value=0))

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(mat, annot=True, fmt="d", cmap="rocket_r", ax=ax, cbar_kws={"label": "transition count"})
ax.set_title("Intent-transition (confusability) matrix\nBanking77 synthetic drift pairs, top-10 intents")
plt.tight_layout()
plt.savefig("eda/05_intent_confusability_matrix.png", dpi=140)
plt.show()

# ===== CELL 22 =====
print('>>> cell 22', flush=True)
summary = {
    "total_sequential_tuples": len(all_df),
    "natural_tuples": len(natural_df),
    "synthetic_tuples": len(all_df) - len(natural_df),
    "overall_drift_rate_pct": round(all_df["drift_label"].mean() * 100, 2),
    "multiwoz_drift_rate_pct": round(drift_by_source.get("multiwoz", float("nan")), 2),
    "sgd_drift_rate_pct": round(drift_by_source.get("sgd", float("nan")), 2),
    "n_unique_intents_all": int(pd.concat([all_df["prev_intent"], all_df["curr_intent"]]).nunique()),
}
pd.Series(summary).to_csv("eda/eda_summary_stats.csv")
pd.Series(summary).to_frame("value")

# ===== CELL 24 =====
print('>>> cell 24', flush=True)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

counts = train_df["curr_intent"].value_counts()
keep = counts[counts >= 5].index
tr = train_df[train_df["curr_intent"].isin(keep)]
te = test_df[test_df["curr_intent"].isin(keep)]

vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
Xtr = vec.fit_transform(tr["message"])
Xte = vec.transform(te["message"])

clf = LogisticRegression(max_iter=1000)
clf.fit(Xtr, tr["curr_intent"])
pred = clf.predict(Xte)

acc = accuracy_score(te["curr_intent"], pred)
f1m = f1_score(te["curr_intent"], pred, average="macro")
print("[Baseline intent classifier: TF-IDF + LogisticRegression]")
print(f"  Test examples: {len(te)}  |  Intent classes: {tr['curr_intent'].nunique()}")
print(f"  Accuracy: {acc*100:.2f}%   Macro-F1: {f1m*100:.2f}%")

# ===== CELL 25 =====
print('>>> cell 25', flush=True)
te = te.copy()
te["pred_curr_intent"] = pred
te["pred_drift"] = (te["pred_curr_intent"] != te["prev_intent"]).astype(int)

p = precision_score(te["drift_label"], te["pred_drift"])
r = recall_score(te["drift_label"], te["pred_drift"])
f1 = f1_score(te["drift_label"], te["pred_drift"])
false_alarm_rate = ((te["pred_drift"] == 1) & (te["drift_label"] == 0)).sum() / (te["drift_label"] == 0).sum()

print("[Naive drift detector: label-comparison, no threshold tuning yet]")
print(f"  Precision: {p*100:.2f}%  Recall: {r*100:.2f}%  F1: {f1*100:.2f}%")
print(f"  False-alarm rate: {false_alarm_rate*100:.2f}%")
print()
print("These are UN-TUNED numbers on the classical baseline only - full DistilBERT/MiniLM")
print("fine-tuning + confidence-threshold calibration is MSE2 scope.")

# ===== CELL 29 =====
print('>>> cell 29', flush=True)
import os, time, json, warnings
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             precision_recall_curve, roc_curve, average_precision_score,
                             roc_auc_score, classification_report)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
np.random.seed(SEED)
os.makedirs("mse2", exist_ok=True)
sns.set_theme(style="whitegrid")

seq = pd.read_csv("data/processed/all_sequences.csv", keep_default_na=False)
seq["drift_label"] = seq["drift_label"].astype(int)
seq["turn_idx"] = seq["turn_idx"].astype(int)
seq["dlg_key"] = seq["source"] + "::" + seq["dialogue_id"].astype(str)
seq = seq.sort_values(["dlg_key", "turn_idx"], kind="stable").reset_index(drop=True)
seq["prev_message"] = seq.groupby("dlg_key")["message"].shift(1)      # NaN for the first stored turn
seq["is_natural"] = seq["source"].isin(["multiwoz", "sgd"])

gap = seq.groupby("dlg_key")["turn_idx"].diff().dropna()
print("turn_idx contiguous inside every dialogue:", bool((gap == 1).all()))

gss = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
tr_idx, tmp_idx = next(gss.split(seq, groups=seq["dlg_key"]))
tmp = seq.iloc[np.sort(tmp_idx)]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
va_rel, te_rel = next(gss2.split(tmp, groups=tmp["dlg_key"]))

tr2 = seq.iloc[np.sort(tr_idx)].reset_index(drop=True)
va2 = tmp.iloc[np.sort(va_rel)].reset_index(drop=True)
te2 = tmp.iloc[np.sort(te_rel)].reset_index(drop=True)

for name, d in [("mse2_train", tr2), ("mse2_val", va2), ("mse2_test", te2)]:
    d.to_csv(f"data/processed/{name}.csv", index=False)

summary = pd.DataFrame({
    "rows": [len(tr2), len(va2), len(te2)],
    "dialogues": [d["dlg_key"].nunique() for d in (tr2, va2, te2)],
    "drift_rate_%": [round(d["drift_label"].mean() * 100, 2) for d in (tr2, va2, te2)],
    "natural_share_%": [round(d["is_natural"].mean() * 100, 1) for d in (tr2, va2, te2)],
}, index=["train", "val", "test"])
print(summary)

# diagnostic: how many test utterances appear verbatim in train (generic turns like "thank you" are expected)
seen = set(tr2["message"])
leak = te2.assign(seen=te2["message"].isin(seen)).groupby("source")["seen"].mean() * 100
print("\nTest messages that also occur verbatim in train (%), by source:")
print(leak.round(2))

# ===== CELL 31 =====
print('>>> cell 31', flush=True)
cnt = tr2["curr_intent"].value_counts()
classes = np.array(sorted(cnt[cnt >= 5].index))
cls2id = {c: i for i, c in enumerate(classes)}
classes_set = set(classes)
tr_k = tr2[tr2["curr_intent"].isin(classes_set)].reset_index(drop=True)   # rows the classifiers train on
print(f"{len(classes)} intent classes kept | {len(tr_k)} of {len(tr2)} training rows used for classification")

CLF_RESULTS = []      # rows of the classifier comparison table
MODEL_PROBS = {}      # name -> {"val": probs, "test": probs}  (aligned with va2 / te2, columns = classes)
EMB_FUNCS = {}        # name -> function(list_of_texts) -> L2-normalised embeddings

SUBSETS = {"overall": lambda d: np.ones(len(d), bool),
           "natural (MultiWOZ+SGD)": lambda d: d["is_natural"].values,
           "synthetic (CLINC+Banking)": lambda d: ~d["is_natural"].values}

def probs_to_pred(probs):
    idx = probs.argmax(axis=1)
    return classes[idx], probs[np.arange(len(probs)), idx]

def clf_metrics(df, pred, mask=None):
    known = df["curr_intent"].isin(classes_set).values
    m = known if mask is None else (known & mask)
    y, p = df["curr_intent"].values[m], np.asarray(pred)[m]
    return {"n": int(m.sum()),
            "accuracy": accuracy_score(y, p),
            "macro_precision": precision_score(y, p, average="macro", zero_division=0),
            "macro_recall": recall_score(y, p, average="macro", zero_division=0),
            "macro_f1": f1_score(y, p, average="macro", zero_division=0)}

def register_classifier(name, label, val_probs, test_probs):
    MODEL_PROBS[name] = {"val": val_probs, "test": test_probs}
    CLF_RESULTS[:] = [r for r in CLF_RESULTS if r["model"] != label]
    pred, _ = probs_to_pred(test_probs)
    for sname, fn in SUBSETS.items():
        r = clf_metrics(te2, pred, fn(te2)); r.update(model=label, subset=sname)
        CLF_RESULTS.append(r)

# ------------------------------------------------------------------ drift detection helpers
def group_bounds(keys):
    change = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return list(zip(np.r_[0, change], np.r_[change, len(keys)]))

def label_change_flags(df, pred, k=1, mode="chained"):
    """1 where the predicted intent is NOT in the reference set. k = size of the rolling window of previous intents."""
    if mode == "oracle":
        return (np.asarray(pred) != df["prev_intent"].values).astype(int)
    keys, prevs = df["dlg_key"].values, df["prev_intent"].values
    flags = np.zeros(len(df), dtype=int)
    for s, e in group_bounds(keys):
        hist = [prevs[s]]                       # seed: gold intent of the opening turn
        for i in range(s, e):
            flags[i] = int(pred[i] not in hist[-k:])
            hist.append(pred[i])
    return flags

def gate(new_flag, conf, tau):
    return ((new_flag == 1) & (conf >= tau)).astype(int)

def drift_metrics(y, flag):
    y, flag = np.asarray(y), np.asarray(flag)
    tp = int(((flag == 1) & (y == 1)).sum()); fp = int(((flag == 1) & (y == 0)).sum())
    fn = int(((flag == 0) & (y == 1)).sum()); tn = int(((flag == 0) & (y == 0)).sum())
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    return dict(precision=P, recall=R, f1=2 * P * R / max(P + R, 1e-12),
                false_alarm_rate=fp / max(fp + tn, 1), missed_drift_rate=fn / max(tp + fn, 1),
                tp=tp, fp=fp, fn=fn, tn=tn, n=len(y))

def best_f1_threshold(y, score, min_thr=None):
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    ok = np.ones(len(thr), bool) if min_thr is None else (thr > min_thr)
    return thr[ok][np.argmax(f1[ok])]

def tune_taus(y, new_flag, conf, far_cap=0.10):
    """Two operating points chosen on VALIDATION data: best-F1 (PR curve) and max-recall with FAR <= far_cap (ROC curve)."""
    score = new_flag * conf
    tau_f1 = best_f1_threshold(y, score, min_thr=0.0)
    fpr, tpr, thr = roc_curve(y, score)
    ok = (fpr <= far_cap) & (thr > 0)
    tau_far = thr[ok][np.argmax(tpr[ok])] if ok.any() else 1.0
    return float(tau_f1), float(tau_far)

def drift_latency(df, flag):
    keys, y = df["dlg_key"].values, df["drift_label"].values
    lats = []
    for s, e in group_bounds(keys):
        pos = [i for i in range(s, e) if y[i] == 1]
        for j, p in enumerate(pos):
            limit = pos[j + 1] if j + 1 < len(pos) else e
            hit = next((i for i in range(p, limit) if flag[i] == 1), None)
            lats.append(np.nan if hit is None else hit - p)
    lats = np.array(lats, float)
    with np.errstate(invalid="ignore"):
        return {"n_drift_events": len(lats),
                "detected_same_turn_%": 100 * np.mean(lats == 0),
                "detected_within_1_turn_%": 100 * np.mean(lats <= 1),
                "missed_%": 100 * np.mean(np.isnan(lats)),
                "mean_latency_turns_(detected)": float(np.nanmean(lats)) if (~np.isnan(lats)).any() else np.nan}

def pct(df, cols):
    out = df.copy()
    for c in cols:
        out[c] = (out[c] * 100).round(2)
    return out

yv, yt = va2["drift_label"].values, te2["drift_label"].values

# ===== CELL 33 =====
print('>>> cell 33', flush=True)
t0 = time.time()
vec0 = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr0 = vec0.fit_transform(tr_k["message"])
Xva0, Xte0 = vec0.transform(va2["message"]), vec0.transform(te2["message"])

lr0 = LogisticRegression(C=1.0, max_iter=200)
lr0.fit(Xtr0, tr_k["curr_intent"].map(cls2id))

def full_probs(model, X):
    """predict_proba aligned to `classes` (a class missing from the fit gets probability 0)."""
    P = np.zeros((X.shape[0], len(classes)))
    P[:, model.classes_] = model.predict_proba(X)
    return P

register_classifier("tfidf_lr_default", "TF-IDF + LR (default C=1)", full_probs(lr0, Xva0), full_probs(lr0, Xte0))
print(f"LR (default) trained in {time.time()-t0:.0f}s")

t0 = time.time()
svm0 = LinearSVC(C=0.5)
svm0.fit(Xtr0, tr_k["curr_intent"].map(cls2id))
svm_pred = classes[svm0.predict(Xte0)]
for sname, fn in SUBSETS.items():
    r = clf_metrics(te2, svm_pred, fn(te2)); r.update(model="TF-IDF + LinearSVM (C=0.5)", subset=sname)
    CLF_RESULTS.append(r)
print(f"LinearSVM trained in {time.time()-t0:.0f}s")

# ===== CELL 35 =====
print('>>> cell 35', flush=True)
try:
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
    HAS_TORCH = True
except Exception as e:
    HAS_TORCH = False
    print("torch/transformers not available -> transformer cells are skipped:", repr(e))

RUN_TRANSFORMER = True
FAST_MODE = False
MAX_TRAIN_ROWS = 60000 if FAST_MODE else None
MAX_LEN = 64
DEVICE = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
if HAS_TORCH:
    print("device:", DEVICE)
    if DEVICE == "cpu" and RUN_TRANSFORMER:
        MAX_TRAIN_ROWS = min(MAX_TRAIN_ROWS or 8000, 8000)
        print(f"CPU only -> training subsample capped at {MAX_TRAIN_ROWS} rows (smoke test only; use Colab/GPU for real results)")

if HAS_TORCH:
    class IntentNet(nn.Module):
        def __init__(self, model_name, n_classes, dropout=0.1):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(model_name)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(self.encoder.config.hidden_size, n_classes)
        def embed(self, ids, mask):
            h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(1) / m.sum(1).clamp(min=1)
        def forward(self, ids, mask):
            return self.head(self.drop(self.embed(ids, mask)))

    def _batched(model, tok, texts, what="probs", bs=256):
        """what = 'probs' (softmax over intents) or 'embed' (L2-normalised mean-pooled embedding)."""
        model.eval()
        texts = [str(t) for t in texts]
        order = np.argsort([len(t) for t in texts])
        chunks = []
        with torch.no_grad():
            for s in range(0, len(texts), bs):
                idx = order[s:s + bs]
                enc = tok([texts[i] for i in idx], truncation=True, max_length=MAX_LEN,
                          padding=True, return_tensors="pt")
                ids, mask = enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE)
                with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda")):
                    if what == "probs":
                        r = torch.softmax(model(ids, mask).float(), dim=-1)
                    else:
                        r = torch.nn.functional.normalize(model.embed(ids, mask).float(), dim=-1)
                chunks.append(r.cpu().numpy())
        arr = np.concatenate(chunks)
        out = np.empty_like(arr)
        out[order] = arr
        return out

    def finetune(model_name, texts, labels, val_texts=None, val_labels=None,
                 lr=5e-5, bs=32, epochs=2, seed=SEED, warmup_frac=0.06, weight_decay=0.01):
        torch.manual_seed(seed); np.random.seed(seed)
        tok = AutoTokenizer.from_pretrained(model_name)
        ids_all = tok([str(t) for t in texts], truncation=True, max_length=MAX_LEN)["input_ids"]
        data = list(zip(ids_all, [int(l) for l in labels]))

        def collate(batch):
            L = max(len(b[0]) for b in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for i, (x, _) in enumerate(batch):
                ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
            return ids, mask, torch.tensor([b[1] for b in batch], dtype=torch.long)

        loader = DataLoader(data, batch_size=bs, shuffle=True, collate_fn=collate)
        model = IntentNet(model_name, len(classes)).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total = len(loader) * epochs
        sched = get_linear_schedule_with_warmup(opt, int(warmup_frac * total), total)
        use_amp = (DEVICE == "cuda")
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        history = []
        best_f1, best_state = -1.0, None
        for ep in range(epochs):
            model.train(); run, nb = 0.0, 0
            for ids, mask, y in loader:
                ids, mask, y = ids.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE, dtype=torch.float16, enabled=use_amp):
                    loss = nn.functional.cross_entropy(model(ids, mask).float(), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step()
                run += loss.item(); nb += 1
            rec = {"epoch": ep + 1, "train_loss": round(run / nb, 4)}
            if val_texts is not None:
                vp = _batched(model, tok, val_texts)
                rec["val_acc"] = round(accuracy_score(val_labels, vp.argmax(1)), 4)
                rec["val_macro_f1"] = round(f1_score(val_labels, vp.argmax(1), average="macro", zero_division=0), 4)
                if rec["val_macro_f1"] > best_f1:
                    best_f1 = rec["val_macro_f1"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append(rec); print(rec)
        if best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        return model, tok, history

# ===== CELL 36 =====
print('>>> cell 36', flush=True)
TRANSFORMERS = {}     # name -> {"model":..., "tok":..., "history":...}

if HAS_TORCH and RUN_TRANSFORMER:
    t0 = time.time()
    sub = tr_k if MAX_TRAIN_ROWS is None else tr_k.sample(n=min(MAX_TRAIN_ROWS, len(tr_k)), random_state=SEED)
    va_k = va2[va2["curr_intent"].isin(classes_set)]
    va_k = va_k.sample(n=min(5000, len(va_k)), random_state=SEED)          # quick per-epoch validation only

    model_d, tok_d, hist_d = finetune(
        "distilbert-base-uncased",
        sub["message"].values, sub["curr_intent"].map(cls2id).values,
        va_k["message"].values, va_k["curr_intent"].map(cls2id).values,
        lr=6e-5, bs=32, epochs=6)
    TRANSFORMERS["distilbert"] = {"model": model_d, "tok": tok_d, "history": hist_d}
    torch.save(model_d.state_dict(), "mse2/distilbert_default.pt")

    pv = _batched(model_d, tok_d, va2["message"].values)
    pt = _batched(model_d, tok_d, te2["message"].values)
    register_classifier("distilbert", "DistilBERT fine-tuned (6 ep)", pv, pt)
    EMB_FUNCS["distilbert"] = lambda texts, m=model_d, t=tok_d: _batched(m, t, texts, "embed")
    print(f"DistilBERT trained + scored in {(time.time()-t0)/60:.1f} min on {DEVICE}")
else:
    print("Transformer run skipped (no torch, or RUN_TRANSFORMER=False). Classical models only.")

# ===== CELL 38 =====
print('>>> cell 38', flush=True)
clf_df = pd.DataFrame(CLF_RESULTS)[["model", "subset", "n", "accuracy", "macro_precision", "macro_recall", "macro_f1"]]
display(pct(clf_df, ["accuracy", "macro_precision", "macro_recall", "macro_f1"]))

# ===== CELL 40 =====
print('>>> cell 40', flush=True)
sub_g = tr_k.sample(n=min(12000, len(tr_k)), random_state=SEED)
va_known = va2[va2["curr_intent"].isin(classes_set)]
grid_rows = []
for ng in [(1, 1), (1, 2)]:
    v = TfidfVectorizer(max_features=30000, ngram_range=ng, min_df=2, sublinear_tf=True)
    Xg = v.fit_transform(sub_g["message"]); Xv = v.transform(va_known["message"])
    for C in ([10, 50] if ng==(1,2) else [10]):
        t0 = time.time()
        m = LogisticRegression(C=C, max_iter=100).fit(Xg, sub_g["curr_intent"].map(cls2id))
        p = classes[m.classes_[m.predict_proba(Xv).argmax(1)]]
        grid_rows.append({"ngram_range": ng, "C": C,
                          "val_accuracy": accuracy_score(va_known["curr_intent"], p),
                          "val_macro_f1": f1_score(va_known["curr_intent"], p, average="macro", zero_division=0),
                          "fit_s": round(time.time() - t0, 1)})
grid_df = pd.DataFrame(grid_rows).sort_values("val_macro_f1", ascending=False)
grid_df.to_csv("mse2/tuning_classical_lr.csv", index=False)
display(pct(grid_df, ["val_accuracy", "val_macro_f1"]))

best_cfg = grid_df.iloc[0]
print("Selected: ngram_range =", best_cfg["ngram_range"], "| C =", float(best_cfg["C"]))

# ===== CELL 41 =====
print('>>> cell 41', flush=True)
t0 = time.time()
vec_t = TfidfVectorizer(max_features=30000, ngram_range=best_cfg["ngram_range"], min_df=2, sublinear_tf=True)
Xtr_t = vec_t.fit_transform(tr_k["message"])
lr_t = LogisticRegression(C=float(best_cfg["C"]), max_iter=200).fit(Xtr_t, tr_k["curr_intent"].map(cls2id))
register_classifier("tfidf_lr_tuned", "TF-IDF + LR (tuned)",
                    full_probs(lr_t, vec_t.transform(va2["message"])),
                    full_probs(lr_t, vec_t.transform(te2["message"])))
print(f"Tuned LR re-fitted on full train in {time.time()-t0:.0f}s")

# model used for drift detection = best validation macro-F1 among registered probabilistic classifiers
def val_macro_f1(name):
    pred, _ = probs_to_pred(MODEL_PROBS[name]["val"])
    return clf_metrics(va2, pred)["macro_f1"]
val_scores = {n: val_macro_f1(n) for n in MODEL_PROBS}
BEST = max(val_scores, key=val_scores.get)
print("Validation macro-F1 per model:", {k: round(v, 4) for k, v in val_scores.items()})
print("Classifier used for the drift detector:", BEST)

# ===== CELL 43 =====
print('>>> cell 43', flush=True)
rows, TAUS = [], {}
for name, pr in MODEL_PROBS.items():
    pv_, cv_ = probs_to_pred(pr["val"]); pt_, ct_ = probs_to_pred(pr["test"])
    for mode in ["oracle", "chained"]:
        nv = label_change_flags(va2, pv_, 1, mode); nt = label_change_flags(te2, pt_, 1, mode)
        tau_f1, tau_far = tune_taus(yv, nv, cv_)
        TAUS[(name, mode)] = (tau_f1, tau_far)
        for det, tau in [("naive (tau=0)", 0.0), ("gated: F1-optimal", tau_f1), ("gated: FAR<=10%", tau_far)]:
            r = drift_metrics(yt, gate(nt, ct_, tau)); r.update(model=name, mode=mode, detector=det, tau=round(tau, 3))
            rows.append(r)
thr_df = pd.DataFrame(rows)[["model", "mode", "detector", "tau", "precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]]
thr_df.to_csv("mse2/drift_threshold_results.csv", index=False)
display(pct(thr_df, ["precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]))

# ===== CELL 44 =====
print('>>> cell 44', flush=True)
# Curves for the selected classifier, chained mode (what a live system sees)
pv_b, cv_b = probs_to_pred(MODEL_PROBS[BEST]["val"]); pt_b, ct_b = probs_to_pred(MODEL_PROBS[BEST]["test"])
nv_b = label_change_flags(va2, pv_b, 1, "chained"); nt_b = label_change_flags(te2, pt_b, 1, "chained")
tau_f1_b, tau_far_b = TAUS[(BEST, "chained")]
score_t = nt_b * ct_b

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
prec, rec, _ = precision_recall_curve(yt, score_t)
ax[0].plot(rec, prec, color="#4C72B0")
naive = drift_metrics(yt, gate(nt_b, ct_b, 0.0)); gF1 = drift_metrics(yt, gate(nt_b, ct_b, tau_f1_b))
ax[0].scatter([naive["recall"]], [naive["precision"]], color="#C44E52", zorder=3, label="naive (tau=0)")
ax[0].scatter([gF1["recall"]], [gF1["precision"]], color="#55A868", zorder=3, label=f"gated tau={tau_f1_b:.2f}")
ax[0].set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall (test), AP={average_precision_score(yt, score_t):.3f}")
ax[0].legend()

fpr, tpr, _ = roc_curve(yt, score_t)
ax[1].plot(fpr, tpr, color="#4C72B0"); ax[1].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[1].set(xlabel="False-alarm rate", ylabel="Recall (TPR)", title=f"ROC (test), AUC={roc_auc_score(yt, score_t):.3f}")

grid = np.linspace(0, 0.99, 45)
sweep = pd.DataFrame([{**drift_metrics(yv, gate(nv_b, cv_b, t)), "tau": t} for t in grid])
for col, lab in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("false_alarm_rate", "False-alarm rate")]:
    ax[2].plot(sweep["tau"], sweep[col], label=lab)
ax[2].axvline(tau_f1_b, color="k", ls=":", lw=1)
ax[2].set(xlabel="confidence threshold tau", title="Threshold sweep (validation)"); ax[2].legend()
plt.tight_layout(); plt.savefig("mse2/07_threshold_calibration.png", dpi=140); plt.show()

# ===== CELL 46 =====
print('>>> cell 46', flush=True)
win_rows = []
for k in [1, 2, 3, 4]:
    nv = label_change_flags(va2, pv_b, k, "chained"); nt = label_change_flags(te2, pt_b, k, "chained")
    tau_k, _ = tune_taus(yv, nv, cv_b)
    val_f1 = drift_metrics(yv, gate(nv, cv_b, tau_k))["f1"]
    flag_t = gate(nt, ct_b, tau_k)
    r = drift_metrics(yt, flag_t)
    lat = drift_latency(te2, flag_t)
    win_rows.append({"window_k": k, "tau": round(tau_k, 3), "val_f1": val_f1, "test_precision": r["precision"],
                     "test_recall": r["recall"], "test_f1": r["f1"], "test_false_alarm_rate": r["false_alarm_rate"],
                     "mean_latency_turns": round(lat["mean_latency_turns_(detected)"], 3),
                     "missed_%": round(lat["missed_%"], 2)})
win_df = pd.DataFrame(win_rows)
win_df.to_csv("mse2/tuning_comparison_window.csv", index=False)
display(pct(win_df, ["val_f1", "test_precision", "test_recall", "test_f1", "test_false_alarm_rate"]))

BEST_K = int(win_df.sort_values("val_f1", ascending=False).iloc[0]["window_k"])
# re-derive tau at full precision for the selected window
nv_final = label_change_flags(va2, pv_b, BEST_K, "chained")
TAU_FINAL = tune_taus(yv, nv_final, cv_b)[0]
nt_final = label_change_flags(te2, pt_b, BEST_K, "chained")
FINAL_FLAGS = gate(nt_final, ct_b, TAU_FINAL)
print(f"Selected primary detector: classifier={BEST}, window k={BEST_K}, tau={TAU_FINAL:.3f}")

# ===== CELL 48 =====
print('>>> cell 48', flush=True)
svd_vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xs = svd_vec.fit_transform(tr2["message"].sample(n=min(60000, len(tr2)), random_state=SEED))
svd = TruncatedSVD(n_components=min(128, Xs.shape[1] - 1), random_state=SEED).fit(Xs)

def embed_tfidf_svd(texts):
    Z = svd.transform(svd_vec.transform([str(t) for t in texts]))
    return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
EMB_FUNCS["tfidf_svd"] = embed_tfidf_svd

def embedding_distance(df, embed):
    d = np.full(len(df), np.nan)
    idx = np.flatnonzero(df["prev_message"].notna().values)
    d[idx] = 1 - (embed(df["message"].values[idx]) * embed(df["prev_message"].values[idx])).sum(1)
    return d

EMB_SCORES, emb_rows, cut_rows = {}, [], []
for ename, efn in EMB_FUNCS.items():
    dv, dt = embedding_distance(va2, efn), embedding_distance(te2, efn)
    mv, mt = ~np.isnan(dv), ~np.isnan(dt)
    for t in np.linspace(0.1, 0.95, 18):
        r = drift_metrics(yv[mv], (dv[mv] >= t).astype(int)); r.update(embedding=ename, cutoff=round(t, 3)); cut_rows.append(r)
    cut = float(best_f1_threshold(yv[mv], dv[mv]))
    EMB_SCORES[ename] = {"val": dv, "test": dt, "cutoff": cut}
    print(f"{ename}: best cosine-distance cut-off on validation = {cut:.3f}")
cut_df = pd.DataFrame(cut_rows)[["embedding", "cutoff", "precision", "recall", "f1", "false_alarm_rate"]]
cut_df.to_csv("mse2/tuning_embedding_cutoff.csv", index=False)
display(pct(cut_df[cut_df["embedding"] == "tfidf_svd"], ["precision", "recall", "f1", "false_alarm_rate"]))

fig, ax = plt.subplots(figsize=(7, 4))
d0 = EMB_SCORES["tfidf_svd"]["val"]; m0 = ~np.isnan(d0)
sns.histplot(x=d0[m0], hue=np.where(yv[m0] == 1, "drift", "no drift"), bins=40, stat="density", common_norm=False, ax=ax)
ax.axvline(EMB_SCORES["tfidf_svd"]["cutoff"], color="k", ls=":")
ax.set(xlabel="cosine distance between consecutive utterances (TF-IDF+SVD)", title="Embedding-distance score (validation)")
plt.tight_layout(); plt.savefig("mse2/07_embedding_distance_hist.png", dpi=140); plt.show()

# ===== CELL 50 =====
print('>>> cell 50', flush=True)
RUN_SWEEP = True       # <-- YOUR TURN: set True once you have GPU time

SWEEP_GRID = [
    {"model_name": "distilbert-base-uncased",                "lr": 3e-5, "bs": 32, "epochs": 4},
    {"model_name": "distilbert-base-uncased",                "lr": 6e-5, "bs": 32, "epochs": 6},
    {"model_name": "distilbert-base-uncased",                "lr": 6e-5, "bs": 64, "epochs": 6},
    {"model_name": "sentence-transformers/all-MiniLM-L6-v2", "lr": 6e-5, "bs": 32, "epochs": 6},
    {"model_name": "roberta-base",                           "lr": 3e-5, "bs": 32, "epochs": 5},
]

SWEEP_RESULTS = []
if RUN_SWEEP and HAS_TORCH:
    sub_s = tr_k if MAX_TRAIN_ROWS is None else tr_k.sample(n=min(MAX_TRAIN_ROWS, len(tr_k)), random_state=SEED)
    va_s = va_known.sample(n=min(5000, len(va_known)), random_state=SEED)
    for cfg in SWEEP_GRID:
        t0 = time.time()
        m, tk, h = finetune(cfg["model_name"], sub_s["message"].values, sub_s["curr_intent"].map(cls2id).values,
                            lr=cfg["lr"], bs=cfg["bs"], epochs=cfg["epochs"])
        p = _batched(m, tk, va_s["message"].values)
        ps = classes[p.argmax(1)]
        t1 = time.time(); [_batched(m, tk, [x]) for x in va_s["message"].values[:50]]
        SWEEP_RESULTS.append({**cfg,
            "val_accuracy": accuracy_score(va_s["curr_intent"], ps),
            "val_macro_f1": f1_score(va_s["curr_intent"], ps, average="macro", zero_division=0),
            "ms_per_message": (time.time() - t1) / 50 * 1000,
            "train_min": (time.time() - t0) / 60})
        del m
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    sweep_df = pd.DataFrame(SWEEP_RESULTS)
    sweep_df.to_csv("mse2/tuning_transformer_sweep.csv", index=False)
    display(sweep_df.sort_values("val_macro_f1", ascending=False))
else:
    print("Transformer sweep not run yet (RUN_SWEEP=False) - this is the remaining hyperparameter-tuning work.")

# ===== CELL 52 =====
print('>>> cell 52', flush=True)
clf_df = pd.DataFrame(CLF_RESULTS)[["model", "subset", "n", "accuracy", "macro_precision", "macro_recall", "macro_f1"]]
clf_df.to_csv("mse2/table_classifier_results.csv", index=False)
display(pct(clf_df, ["accuracy", "macro_precision", "macro_recall", "macro_f1"]))

pred_best_test, _ = probs_to_pred(MODEL_PROBS[BEST]["test"])
known_t = te2["curr_intent"].isin(classes_set).values
rep = classification_report(te2["curr_intent"].values[known_t], pred_best_test[known_t], output_dict=True, zero_division=0)
per_intent = (pd.DataFrame(rep).T.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
              .rename_axis("intent").reset_index())
per_intent.to_csv("mse2/per_intent_metrics.csv", index=False)
print(f"Per-intent metrics for '{BEST}' saved to mse2/per_intent_metrics.csv")
print("\nWeakest intents (support >= 20):")
display(per_intent[per_intent["support"] >= 20].sort_values("f1-score").head(12).round(3))

# ===== CELL 54 =====
print('>>> cell 54', flush=True)
def eval_rows(label, flag, df=te2, mask_extra=None):
    out = []
    for sname, fn in SUBSETS.items():
        m = fn(df) if mask_extra is None else (fn(df) & mask_extra)
        r = drift_metrics(df["drift_label"].values[m], np.asarray(flag)[m]); r.update(detector=label, subset=sname)
        out.append(r)
    return out

# --- naive full-conversation re-classification baseline (same tuned LR, different mechanism) ---
def full_reclass_flags(df, vec, clf):
    keys, msgs, prevs = df["dlg_key"].values, df["message"].values, df["prev_intent"].values
    cum = [None] * len(df)
    for s, e in group_bounds(keys):
        run = []
        for i in range(s, e):
            run.append(msgs[i]); cum[i] = " ".join(run)
    t0 = time.time()
    P = classes[clf.classes_[clf.predict_proba(vec.transform(cum)).argmax(1)]]
    elapsed = time.time() - t0
    flags = np.zeros(len(df), int)
    for s, e in group_bounds(keys):
        last = prevs[s]
        for i in range(s, e):
            flags[i] = int(P[i] != last); last = P[i]
    return flags, sum(len(c.split()) for c in cum), elapsed

flag_full, tok_full, sec_full = full_reclass_flags(te2, vec_t, lr_t)

# per-turn (ours) cost with the same classifier, for a like-for-like compute comparison
t0 = time.time(); _ = lr_t.predict_proba(vec_t.transform(te2["message"].values)); sec_ours = time.time() - t0
tok_ours = sum(len(str(m).split()) for m in te2["message"].values)

tabA = []
tabA += eval_rows("Full re-classification each turn (naive, TF-IDF+LR tuned)", flag_full)
for name in MODEL_PROBS:
    pt_, ct_ = probs_to_pred(MODEL_PROBS[name]["test"])
    nt_ = label_change_flags(te2, pt_, 1, "chained")
    tf1, tfar = TAUS[(name, "chained")]
    tabA += eval_rows(f"Label comparator, naive tau=0 [{name}]", gate(nt_, ct_, 0.0))
    tabA += eval_rows(f"Label comparator, gated F1-opt [{name}]", gate(nt_, ct_, tf1))
    tabA += eval_rows(f"Label comparator, gated FAR<=10% [{name}]", gate(nt_, ct_, tfar))
tabA += eval_rows(f"PRIMARY: {BEST}, window k={BEST_K}, tau={TAU_FINAL:.2f}", FINAL_FLAGS)
tabA_df = pd.DataFrame(tabA)[["detector", "subset", "n", "precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]]
tabA_df.to_csv("mse2/table_drift_results_A.csv", index=False)
print("Table A - drift detection, all test transitions")
display(pct(tabA_df, ["precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]))

# ===== CELL 55 =====
print('>>> cell 55', flush=True)
# Table B: head-to-head on turns >= 2 (embedding detector needs the previous utterance)
m2 = te2["prev_message"].notna().values
tabB = eval_rows(f"Label comparator PRIMARY ({BEST}, k={BEST_K})", FINAL_FLAGS, mask_extra=m2)
score_label = (nt_final * ct_b)
cmp_rows = [{"detector": "label comparator (new-intent x confidence)",
             "AP": average_precision_score(yt[m2], score_label[m2]), "ROC_AUC": roc_auc_score(yt[m2], score_label[m2])}]
for ename, sc in EMB_SCORES.items():
    flag_e = np.zeros(len(te2), int); ok = ~np.isnan(sc["test"]); flag_e[ok] = (sc["test"][ok] >= sc["cutoff"]).astype(int)
    tabB += eval_rows(f"Embedding distance [{ename}], cut-off={sc['cutoff']:.2f}", flag_e, mask_extra=m2)
    cmp_rows.append({"detector": f"embedding cosine distance [{ename}]",
                     "AP": average_precision_score(yt[ok], sc["test"][ok]), "ROC_AUC": roc_auc_score(yt[ok], sc["test"][ok])})
tabB_df = pd.DataFrame(tabB)[["detector", "subset", "n", "precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]]
tabB_df.to_csv("mse2/table_drift_results_B.csv", index=False)
print("Table B - label comparator vs. embedding distance (turn >= 2)")
display(pct(tabB_df, ["precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]))
print("Threshold-free ranking quality (higher is better):")
display(pd.DataFrame(cmp_rows).round(4))

# ===== CELL 57 =====
print('>>> cell 57', flush=True)
lat_rows = []
for sname, fn in SUBSETS.items():
    m = fn(te2)
    for label, flag in [(f"Label comparator + gating (PRIMARY, k={BEST_K})", FINAL_FLAGS),
                        ("Full re-classification every turn (naive)", flag_full)]:
        r = drift_latency(te2[m], np.asarray(flag)[m]); r.update(detector=label, subset=sname)
        lat_rows.append(r)
lat_df = pd.DataFrame(lat_rows)[["detector", "subset", "n_drift_events", "detected_same_turn_%", "detected_within_1_turn_%",
                                  "missed_%", "mean_latency_turns_(detected)"]].round(3)
lat_df.to_csv("mse2/table_drift_latency.csv", index=False)
display(lat_df)

cost_df = pd.DataFrame([
    {"approach": "Per-turn label comparator (classify current utterance only)", "words_classified": tok_ours, "seconds": round(sec_ours, 3)},
    {"approach": "Full re-classification (concatenate all turns so far)", "words_classified": tok_full, "seconds": round(sec_full, 3)}])
cost_df["relative_words"] = (cost_df["words_classified"] / tok_ours).round(2)
cost_df.to_csv("mse2/table_compute_cost.csv", index=False)
display(cost_df)

fig, ax = plt.subplots(figsize=(7, 4))
plot_df = lat_df[lat_df["subset"] == "overall"].set_index("detector")[["detected_same_turn_%", "detected_within_1_turn_%", "missed_%"]]
plot_df.plot(kind="bar", ax=ax, color=["#55A868", "#4C72B0", "#C44E52"]); ax.set_ylabel("% of true drift events")
ax.set_title("Drift-detection latency (test, overall)"); plt.xticks(rotation=15, ha="right")
plt.tight_layout(); plt.savefig("mse2/08_latency.png", dpi=140); plt.show()

# ===== CELL 59 =====
print('>>> cell 59', flush=True)
an = te2.assign(pred=pt_b, conf=ct_b, flag=FINAL_FLAGS)
fp = an[(an["drift_label"] == 0) & (an["flag"] == 1)]
fn = an[(an["drift_label"] == 1) & (an["flag"] == 0)]
print(f"False alarms: {len(fp)}   Missed drifts: {len(fn)}   (of {int(an['drift_label'].sum())} true drifts)")

if len(fp):
    print(f"\nFalse alarms where the CURRENT utterance was misclassified: {(fp['pred'] != fp['curr_intent']).mean()*100:.1f}%"
          f"  (the rest come from a wrong REFERENCE: the previous turn was misclassified)")
if len(fn):
    print(f"Missed drifts where the classifier DID predict the new intent but gating/window suppressed it: "
          f"{(fn['pred'] == fn['curr_intent']).mean()*100:.1f}%   |   classifier predicted a wrong intent: {(fn['pred'] != fn['curr_intent']).mean()*100:.1f}%")

print("\nTop intent pairs behind FALSE ALARMS (true intent -> predicted intent):")
display(fp.groupby(["curr_intent", "pred"]).size().reset_index(name="n").sort_values("n", ascending=False).head(10))
print("Top transitions that were MISSED (previous true intent -> new true intent):")
display(fn.groupby(["prev_intent", "curr_intent"]).size().reset_index(name="n").sort_values("n", ascending=False).head(10))

print("False-alarm rate / missed-drift rate by source:")
by_src = an.groupby("source").apply(lambda g: pd.Series({
    "false_alarm_rate_%": 100 * ((g["flag"] == 1) & (g["drift_label"] == 0)).sum() / max((g["drift_label"] == 0).sum(), 1),
    "missed_drift_rate_%": 100 * ((g["flag"] == 0) & (g["drift_label"] == 1)).sum() / max((g["drift_label"] == 1).sum(), 1)})).round(2)
display(by_src)

# ===== CELL 60 =====
print('>>> cell 60', flush=True)
# actual classifier confusions (true -> predicted), top-12 most involved intents
wrong = an[(an["curr_intent"].isin(classes_set)) & (an["pred"] != an["curr_intent"])]
pairs = wrong.groupby(["curr_intent", "pred"]).size().reset_index(name="n").sort_values("n", ascending=False)
pairs.head(50).to_csv("mse2/top_confused_intent_pairs.csv", index=False)
top_int = pd.Index(pd.concat([pairs["curr_intent"], pairs["pred"]]).value_counts().head(12).index)
mat = (wrong[wrong["curr_intent"].isin(top_int) & wrong["pred"].isin(top_int)]
       .groupby(["curr_intent", "pred"]).size().unstack(fill_value=0)
       .reindex(index=top_int, columns=top_int, fill_value=0))
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(mat, annot=True, fmt="d", cmap="rocket_r", ax=ax, cbar_kws={"label": "# misclassified test turns"})
ax.set(xlabel="predicted intent", ylabel="true intent", title=f"Actual confusions of '{BEST}' (test)")
plt.tight_layout(); plt.savefig("mse2/08_actual_confusion_matrix.png", dpi=140); plt.show()

# ===== CELL 62 =====
print('>>> cell 62', flush=True)
def ms_per_message(fn, texts, n=100):
    texts = list(texts)[:n]
    fn(texts[0])                                     # warm-up
    t0 = time.time()
    for t in texts: fn(t)
    return (time.time() - t0) / len(texts) * 1000

sample_msgs = te2["message"].values
speed = [{"model": "TF-IDF + LR (tuned)", "ms_per_message": ms_per_message(lambda t: lr_t.predict_proba(vec_t.transform([t])), sample_msgs)}]
if "distilbert" in TRANSFORMERS:
    md_, tk_ = TRANSFORMERS["distilbert"]["model"], TRANSFORMERS["distilbert"]["tok"]
    speed.append({"model": f"DistilBERT ({DEVICE}, batch=1)", "ms_per_message": ms_per_message(lambda t: _batched(md_, tk_, [t]), sample_msgs)})
speed_df = pd.DataFrame(speed).round(2)
speed_df.to_csv("mse2/table_inference_speed.csv", index=False)
display(speed_df)

# ===== CELL 63 =====
print('>>> cell 63', flush=True)
# One-glance export of the headline numbers (all CSVs are in ./mse2/ and map onto the paper's result tables)
print("Files written to mse2/ :")
for f in sorted(os.listdir("mse2")):
    print("  ", f)

# ===== CELL 66 =====
print('>>> cell 66', flush=True)
import math, joblib, sklearn
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
os.makedirs("ese", exist_ok=True)

Pv_all, Pt_all = MODEL_PROBS[BEST]["val"], MODEL_PROBS[BEST]["test"]
print("ESE sections build on:", BEST, "| window k =", BEST_K, "| tau =", round(TAU_FINAL, 3))

# ===== CELL 68 =====
print('>>> cell 68', flush=True)
def stale_signal(df, probs, k=1):
    keys, prevs = df["dlg_key"].values, df["prev_intent"].values
    pred = classes[probs.argmax(1)]
    s, e = np.zeros(len(df)), np.zeros(len(df), int)
    for a, b in group_bounds(keys):
        hist = [prevs[a]]                                   # same gold seed as the chained primary detector
        for i in range(a, b):
            ref = hist[-1]
            s[i] = 1 - probs[i, cls2id[ref]] if ref in cls2id else 1.0
            e[i] = int(pred[i] not in hist[-k:])
            hist.append(pred[i])
    return s, e

class PageHinkley:
    def __init__(self, delta, lam): self.d, self.l = delta, lam; self.reset()
    def reset(self): self.n, self.mean, self.cum, self.cmin = 0, 0.0, 0.0, 0.0
    def update(self, x):
        self.n += 1; self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.d; self.cmin = min(self.cmin, self.cum)
        if self.cum - self.cmin > self.l: self.reset(); return True
        return False

class DDM:                                                   # Gama et al. 2004: p + s  >  p_min + m * s_min
    def __init__(self, n_min, mult): self.n_min, self.m = n_min, mult; self.reset()
    def reset(self): self.n, self.p, self.pmin, self.smin, self.psmin = 0, 0.0, 0.0, 0.0, float("inf")
    def update(self, x):
        self.n += 1; self.p += (x - self.p) / self.n
        sd = math.sqrt(self.p * (1 - self.p) / self.n)
        if self.n < self.n_min: return False
        if self.p + sd < self.psmin: self.pmin, self.smin, self.psmin = self.p, sd, self.p + sd
        if self.p + sd > self.pmin + self.m * self.smin + 1e-12 and self.p > self.pmin: self.reset(); return True
        return False

class ADWINStyle:                                            # window split test with a (scaled) Hoeffding bound, as in ADWIN
    def __init__(self, c, maxw=30, delta=0.05): self.c, self.maxw, self.delta = c, maxw, delta; self.w = []
    def reset(self): self.w = []
    def update(self, x):
        self.w = (self.w + [x])[-self.maxw:]; n = len(self.w)
        if n < 3: return False
        cs = np.cumsum(self.w)
        for cut in range(1, n):
            n0, n1 = cut, n - cut
            m = 1 / (1 / n0 + 1 / n1)
            eps = self.c * math.sqrt(math.log(4 * n / self.delta) / (2 * m))
            if cs[-1] / n - cs[cut - 1] / n0 > 0 and abs(cs[cut - 1] / n0 - (cs[-1] - cs[cut - 1]) / n1) >= eps:
                self.w = self.w[cut:]; return True
        return False

def run_detector(df, signal, make):
    keys, flags = df["dlg_key"].values, np.zeros(len(df), int)
    for a, b in group_bounds(keys):
        det = make()
        for i in range(a, b):
            if det.update(signal[i]): flags[i] = 1
    return flags

sv, ev = stale_signal(va2, Pv_all); st_, et_ = stale_signal(te2, Pt_all)
CD = {"Page-Hinkley": ("s", lambda p: PageHinkley(**p), [dict(delta=d, lam=l) for d in (0.05, 0.1, 0.2) for l in (0.2, 0.4, 0.8, 1.6)]),
      "DDM":          ("e", lambda p: DDM(**p),          [dict(n_min=n, mult=m) for n in (2, 3, 5) for m in (1, 2, 3)]),
      "ADWIN-style":  ("s", lambda p: ADWINStyle(**p),   [dict(c=c) for c in (0.15, 0.3, 0.5, 1.0)])}
CD_FLAGS, CD_CFG, cd_rows = {}, {}, []
for name, (sig, mk, grid_) in CD.items():
    best_f1, best_p = -1, None
    for p in grid_:
        f = run_detector(va2, sv if sig == "s" else ev, lambda: mk(p))
        r = drift_metrics(yv, f)
        if r["f1"] > best_f1: best_f1, best_p = r["f1"], p
    CD_CFG[name] = best_p
    CD_FLAGS[name] = run_detector(te2, st_ if sig == "s" else et_, lambda: mk(best_p))
    r = drift_metrics(yt, CD_FLAGS[name]); r.update(detector=name, config=str(best_p), val_f1=best_f1); cd_rows.append(r)
cd_df = pd.DataFrame(cd_rows)[["detector", "config", "val_f1", "precision", "recall", "f1", "false_alarm_rate"]]
cd_df.to_csv("ese/table_generic_drift_baselines.csv", index=False)
display(pct(cd_df, ["val_f1", "precision", "recall", "f1", "false_alarm_rate"]))

# ===== CELL 70 =====
print('>>> cell 70', flush=True)
EMB_NAME = "distilbert" if "distilbert" in EMB_SCORES else "tfidf_svd"

def _prob_stats(probs):
    part = np.partition(probs, -2, axis=1)
    top1, top2 = part[:, -1], part[:, -2]
    p = np.clip(probs, 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(1) / math.log(probs.shape[1])
    return top1, top1 - top2, ent

def hybrid_features(df, probs, emb_dist, split="val"):
    pred = classes[probs.argmax(1)]
    conf, margin, ent = _prob_stats(probs)
    nf1 = label_change_flags(df, pred, 1, "chained")
    nf2 = label_change_flags(df, pred, 2, "chained")
    nf3 = label_change_flags(df, pred, 3, "chained")
    nf4 = label_change_flags(df, pred, 4, "chained")
    s, _ = stale_signal(df, probs)
    has = (~np.isnan(emb_dist)).astype(float); d = np.nan_to_num(emb_dist, nan=0.0)
    cols = [nf1, nf2, nf3, nf4, conf, margin, ent, nf1 * conf, nf3 * conf, 1 - s, d, has, np.minimum(df["turn_idx"].values, 10) / 10]
    other = "tfidf_lr_tuned" if BEST != "tfidf_lr_tuned" else ("distilbert" if "distilbert" in MODEL_PROBS else None)
    if other and other in MODEL_PROBS:
        po = MODEL_PROBS[other][split]
        pred_o = classes[po.argmax(1)]
        conf_o, margin_o, ent_o = _prob_stats(po)
        nf1_o = label_change_flags(df, pred_o, 1, "chained")
        nf3_o = label_change_flags(df, pred_o, 3, "chained")
        so, _ = stale_signal(df, po)
        cols += [nf1_o, nf3_o, conf_o, margin_o, ent_o, 1 - so, (pred == pred_o).astype(float)]
    return np.column_stack(cols)

Xv_h = hybrid_features(va2, Pv_all, EMB_SCORES[EMB_NAME]["val"], "val")
Xt_h = hybrid_features(te2, Pt_all, EMB_SCORES[EMB_NAME]["test"], "test")
hgb = lambda: HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.05, min_samples_leaf=25, l2_regularization=1.0, random_state=SEED)
oof = cross_val_predict(hgb(), Xv_h, yv, cv=GroupKFold(5), groups=va2["dlg_key"].values, method="predict_proba")[:, 1]
tau_h = float(best_f1_threshold(yv, oof))
hyb = hgb().fit(Xv_h, yv)
HYBRID_FLAGS = (hyb.predict_proba(Xt_h)[:, 1] >= tau_h).astype(int)
print(f"embedding source: {EMB_NAME} | hybrid threshold (OOF-val best F1) = {tau_h:.3f}")
display(pct(pd.DataFrame(eval_rows("Hybrid detector (stacked)", HYBRID_FLAGS))[["detector", "subset", "n", "precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]],
            ["precision", "recall", "f1", "false_alarm_rate", "missed_drift_rate"]))

# ===== CELL 72 =====
print('>>> cell 72', flush=True)
pt_n, ct_n = probs_to_pred(Pt_all)
emb_flag = np.zeros(len(te2), int); ok_ = ~np.isnan(EMB_SCORES[EMB_NAME]["test"])
emb_flag[ok_] = (EMB_SCORES[EMB_NAME]["test"][ok_] >= EMB_SCORES[EMB_NAME]["cutoff"]).astype(int)
nt1 = label_change_flags(te2, pt_n, 1, "chained")
DETS = {
    "Full re-classification each turn (naive)":          flag_full,
    "Generic: Page-Hinkley":                             CD_FLAGS["Page-Hinkley"],
    "Generic: DDM":                                      CD_FLAGS["DDM"],
    "Generic: ADWIN-style":                              CD_FLAGS["ADWIN-style"],
    f"Embedding distance [{EMB_NAME}]":                  emb_flag,
    "Label comparator, naive (tau = 0)":                 gate(nt1, ct_n, 0.0),
    "Label comparator + gating (k = 1)":                 gate(nt1, ct_n, TAUS[(BEST, "chained")][0]),
    f"PRIMARY: gating + window (k = {BEST_K})":          FINAL_FLAGS,
    "Hybrid (stacked) - extension":                      HYBRID_FLAGS,
}
PRIM = f"PRIMARY: gating + window (k = {BEST_K})"

def dlg_counts(df, flag):
    y, f = df["drift_label"].values, np.asarray(flag)
    g = pd.DataFrame({"k": df["dlg_key"].values, "tp": (f == 1) & (y == 1), "fp": (f == 1) & (y == 0),
                      "fn": (f == 0) & (y == 1), "tn": (f == 0) & (y == 0)}).groupby("k").sum()
    return g[["tp", "fp", "fn", "tn"]].values.astype(float)

def prf(S):                                   # S: (B, 4) summed counts
    tp, fp, fn, tn = S.T
    P = tp / np.maximum(tp + fp, 1); R = tp / np.maximum(tp + fn, 1)
    return 2 * P * R / np.maximum(P + R, 1e-12)

rng = np.random.default_rng(SEED); n_d = len(dlg_counts(te2, FINAL_FLAGS)); B = 1000
idx = rng.integers(0, n_d, (B, n_d))
f1_boot = {n: prf(dlg_counts(te2, f)[idx].sum(1)) for n, f in DETS.items()}
rows = []
for n, f in DETS.items():
    r = drift_metrics(yt, f); lat = drift_latency(te2, f); lo, hi = np.percentile(f1_boot[n], [2.5, 97.5])
    dlo, dhi = np.percentile(f1_boot[PRIM] - f1_boot[n], [2.5, 97.5])
    rows.append({"detector": n, "precision": r["precision"], "recall": r["recall"], "f1": r["f1"], "f1_ci_lo": lo, "f1_ci_hi": hi,
                 "false_alarm_rate": r["false_alarm_rate"], "same_turn_%": lat["detected_same_turn_%"],
                 "missed_%": lat["missed_%"], "primary_minus_this_F1_CI": f"[{dlo*100:+.1f}, {dhi*100:+.1f}]"})
master_df = pd.DataFrame(rows)
master_df.to_csv("ese/table_master_comparison.csv", index=False)
display(pct(master_df, ["precision", "recall", "f1", "f1_ci_lo", "f1_ci_hi", "false_alarm_rate"]).round(2))

# ===== CELL 74 =====
print('>>> cell 74', flush=True)
def ece_bins(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1); out = []; e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append((conf[m].mean(), correct[m].mean(), m.sum())); e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e, out

known_t = te2["curr_intent"].isin(classes_set).values
corr_ = (pt_n == te2["curr_intent"].values)
cal_rows = []
for sname, fn in SUBSETS.items():
    m = known_t & fn(te2)
    cal_rows.append({"subset": sname, "n": int(m.sum()), "accuracy_%": 100 * corr_[m].mean(), "mean_confidence_%": 100 * ct_n[m].mean(),
                     "ECE_%": 100 * ece_bins(ct_n[m], corr_[m])[0]})
cal_df = pd.DataFrame(cal_rows).round(2); cal_df.to_csv("ese/table_calibration.csv", index=False); display(cal_df)

_, pts = ece_bins(ct_n[known_t], corr_[known_t])
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color="#4C72B0", label=BEST)
ax.set(xlabel="mean confidence", ylabel="empirical accuracy", title="Reliability diagram (test)"); ax.legend()
plt.tight_layout(); plt.savefig("ese/10_reliability.png", dpi=160); plt.show()

# ===== CELL 76 =====
print('>>> cell 76', flush=True)
an = te2.assign(pred=pt_b, conf=ct_b, flag=FINAL_FLAGS)
an["n_tok"] = an["message"].str.split().str.len(); an["short (<=3 tok)"] = an["n_tok"] <= 3
dom = lambda x: x.split("_")[-1] if "_" in x else x
an["drift_type"] = "-"
mw_d = (an["source"] == "multiwoz") & (an["drift_label"] == 1)
an.loc[mw_d, "drift_type"] = np.where(an.loc[mw_d, "prev_intent"].map(dom) == an.loc[mw_d, "curr_intent"].map(dom), "MultiWOZ within-domain", "MultiWOZ cross-domain")
an.loc[(an["source"] == "banking77") & (an["drift_label"] == 1), "drift_type"] = "Banking77 (within-domain)"
an.loc[(an["source"] == "clinc150") & (an["drift_label"] == 1), "drift_type"] = "CLINC150 (cross-domain)"
an.loc[(an["source"] == "sgd") & (an["drift_label"] == 1), "drift_type"] = "SGD (intent change)"

rec_tab = (an[an["drift_label"] == 1].groupby("drift_type")["flag"].agg(["mean", "count"])
           .rename(columns={"mean": "recall", "count": "n_drifts"}).assign(recall=lambda d: (d["recall"] * 100).round(1)))
print("Recall of the primary detector by drift type:"); display(rec_tab)

short_tab = an.groupby("short (<=3 tok)").apply(lambda g: pd.Series({
    "n": len(g), "recall_%": 100 * g.loc[g.drift_label == 1, "flag"].mean(),
    "false_alarm_rate_%": 100 * g.loc[g.drift_label == 0, "flag"].mean(),
    "classifier_acc_%": 100 * (g["pred"] == g["curr_intent"]).mean()})).round(1)
print("Short vs longer utterances:"); display(short_tab)

fa = an[(an.drift_label == 0) & (an.flag == 1)]; ms = an[(an.drift_label == 1) & (an.flag == 0)]
origin = pd.Series({"false alarms": len(fa),
    "...current turn misclassified (%)": 100 * (fa["pred"] != fa["curr_intent"]).mean() if len(fa) else np.nan,
    "missed drifts": len(ms),
    "...classifier predicted a wrong intent (%)": 100 * (ms["pred"] != ms["curr_intent"]).mean() if len(ms) else np.nan,
    "...predicted correctly but gate/window suppressed (%)": 100 * (ms["pred"] == ms["curr_intent"]).mean() if len(ms) else np.nan}).round(1)
print("Error origin:"); display(origin.to_frame("value"))

pos_tab = an[an["turn_idx"] <= 10].groupby("turn_idx").apply(lambda g: pd.Series({
    "recall_%": 100 * g.loc[g.drift_label == 1, "flag"].mean(), "false_alarm_%": 100 * g.loc[g.drift_label == 0, "flag"].mean(), "n": len(g)})).round(1)
fig, ax = plt.subplots(figsize=(6.4, 3.8)); pos_tab[["recall_%", "false_alarm_%"]].plot(ax=ax, marker="o")
ax.set(xlabel="turn position", ylabel="%", title="Primary detector vs. turn position (test)"); plt.tight_layout(); plt.savefig("ese/10_turn_position.png", dpi=160); plt.show()
for n_, t_ in [("failure_by_drift_type", rec_tab), ("failure_short_utterances", short_tab), ("failure_error_origin", origin.to_frame("value")), ("failure_turn_position", pos_tab)]:
    t_.to_csv(f"ese/table_{n_}.csv")

# ===== CELL 78 =====
print('>>> cell 78', flush=True)
ONT = {s_: set(g_["curr_intent"]) | set(g_["prev_intent"]) for s_, g_ in seq.groupby("source")}
an["pred_in_own_ontology"] = [p in ONT[s_] for p, s_ in zip(an["pred"], an["source"])]
fa_ = an[(an["drift_label"] == 0) & (an["flag"] == 1)]
FA_OUT_ONT = 100 * (~fa_["pred_in_own_ontology"]).mean()
print(f"False alarms whose predicted intent lies outside the dialogue\'s own ontology: {FA_OUT_ONT:.1f}%  (all test turns: {100*(~an['pred_in_own_ontology']).mean():.1f}%)")
display(fa_.groupby("source").apply(lambda g: pd.Series({"false_alarms": len(g), "outside_own_ontology_%": 100 * (~g["pred_in_own_ontology"]).mean()})).round(1))

mask_ = np.array([[c in ONT[s_] for c in classes] for s_ in te2["source"].values])
Pm = Pt_all * mask_; Pm = Pm / np.maximum(Pm.sum(1, keepdims=True), 1e-12)
pm_, cm_ = probs_to_pred(Pm)
fm_ = gate(label_change_flags(te2, pm_, BEST_K, "chained"), cm_, TAU_FINAL)
ont_rows = []
for nm_, f_ in [("unmasked (as deployed)", FINAL_FLAGS), ("ontology-consistent decoding", fm_)]:
    for sname, fn in SUBSETS.items():
        m_ = fn(te2); r = drift_metrics(yt[m_], f_[m_]); r.update(decoding=nm_, subset=sname); ont_rows.append(r)
ont_df = pd.DataFrame(ont_rows)[["decoding", "subset", "precision", "recall", "f1", "false_alarm_rate"]]
ont_df.to_csv("ese/table_ontology_masking.csv", index=False); display(pct(ont_df, ["precision", "recall", "f1", "false_alarm_rate"]))

# ===== CELL 80 =====
print('>>> cell 80', flush=True)
w = te2["message"].str.split().str.len().values
cum = te2.assign(w=w).groupby("dlg_key")["w"].cumsum().values
cp = pd.DataFrame({"turn": te2["turn_idx"].values, "per-turn comparator (ours)": w, "full re-classification": cum}).groupby("turn").mean().loc[1:12]
cp["cost ratio"] = (cp["full re-classification"] / cp["per-turn comparator (ours)"]).round(2)
cp.round(2).to_csv("ese/table_cost_vs_turn.csv"); display(cp.round(2))
fig, ax = plt.subplots(figsize=(6.4, 3.8)); cp[["per-turn comparator (ours)", "full re-classification"]].plot(ax=ax, marker="o")
ax.set(xlabel="turn position", ylabel="avg. words classified at that turn", title="Per-turn cost vs. conversation length"); plt.tight_layout(); plt.savefig("ese/10_cost_vs_turn.png", dpi=160); plt.show()

# ===== CELL 82 =====
print('>>> cell 82', flush=True)
os.makedirs("webapp/model", exist_ok=True)
EXPORT_TRANSFORMER = True
clf_obj = lr_t
if hasattr(clf_obj, "coef_"): clf_obj.coef_ = clf_obj.coef_.astype(np.float32)       # halves the file size, no measurable effect
cfg = {"classes": classes.tolist(), "k": int(BEST_K), "tau": float(TAU_FINAL), "backend": "tfidf_lr", "best_name": BEST,
       "sklearn_version": sklearn.__version__, "emb_cutoff": float(EMB_SCORES["tfidf_svd"]["cutoff"])}
joblib.dump({"vec": vec_t, "clf": clf_obj, "cls2id": cls2id}, "webapp/model/tfidf_lr.joblib", compress=3)
json.dump(cfg, open("webapp/model/config.json", "w"), indent=1)
json.dump({s_: sorted(str(c_) for c_ in set(g_["curr_intent"]) if c_ in classes_set) for s_, g_ in seq.groupby("source")},
          open("webapp/model/ontologies.json", "w"))          # lets the app restrict predictions to ONE intent vocabulary (see 10.5b)

demo = []
for key, g in te2.groupby("dlg_key"):
    if 5 <= len(g) <= 9 and g["drift_label"].sum() >= 1 and g["curr_intent"].isin(classes_set).all():
        demo.append({"id": key, "source": g["source"].iloc[0], "turns": [{"text": m, "gold_intent": c, "gold_drift": int(d)}
                     for m, c, d in zip(g["message"], g["curr_intent"], g["drift_label"])]})
rng_ = np.random.default_rng(SEED); demo = [demo[i] for i in rng_.permutation(len(demo))[:12]]
json.dump(demo, open("webapp/model/demo_conversations.json", "w"), indent=1)
print("sklearn", sklearn.__version__, "| model MB:", round(os.path.getsize("webapp/model/tfidf_lr.joblib") / 1e6, 1), "| demo conversations:", len(demo))

if EXPORT_TRANSFORMER and "distilbert" in TRANSFORMERS:
    torch.save(TRANSFORMERS["distilbert"]["model"].state_dict(), "webapp/model/transformer.pt")
    TRANSFORMERS["distilbert"]["tok"].save_pretrained("webapp/model/tokenizer")
    cfg.update(backend="transformer", model_name="distilbert-base-uncased"); json.dump(cfg, open("webapp/model/config.json", "w"), indent=1)

# ===== CELL 84 =====
print('>>> cell 84', flush=True)
os.makedirs("paper", exist_ok=True)
f1 = lambda x: f"{100*x:.1f}"
def tex_table(df, cols, header, fmt, caption, label, align=None):
    align = align or "l" + "r" * (len(cols) - 1)
    L = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\small", r"\resizebox{\columnwidth}{!}{%",
         rf"\begin{{tabular}}{{{align}}}", r"\hline", " & ".join(header) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        L.append(" & ".join(fmt[i](r[c]) if i < len(fmt) and fmt[i] else esc(r[c]) for i, c in enumerate(cols)) + r" \\")
    L += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L)

esc = lambda s: str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
# T1 dataset
t1 = pd.DataFrame({"split": ["train", "val", "test"], "rows": [len(tr2), len(va2), len(te2)], "dlg": [d["dlg_key"].nunique() for d in (tr2, va2, te2)],
                   "drift": [d["drift_label"].mean() for d in (tr2, va2, te2)], "nat": [d["is_natural"].mean() for d in (tr2, va2, te2)]})
open("paper/tab_dataset.tex", "w").write(tex_table(t1, ["split", "rows", "dlg", "drift", "nat"], ["Split", "Turn pairs", "Dialogues", "Drift \\%", "Natural \\%"],
    [esc, lambda v: f"{int(v):,}", lambda v: f"{int(v):,}", f1, f1], "Dataset splits (dialogue-grouped).", "tab:data"))
# T2 classifier (overall + natural + synthetic accuracy / macro-F1 by model)
cl = clf_df.copy(); cl["subset"] = cl["subset"].str.split(" ").str[0]
cw = cl.pivot_table(index="model", columns="subset", values=["accuracy", "macro_f1"]).reset_index()
cw.columns = ["model"] + [f"{a}_{b}" for a, b in cw.columns[1:]]
cc = ["model", "accuracy_overall", "macro_f1_overall", "accuracy_natural", "accuracy_synthetic"]
open("paper/tab_classifier.tex", "w").write(tex_table(cw, cc, ["Model", "Acc.", "Macro-F1", "Acc. nat.", "Acc. synth."], [esc, f1, f1, f1, f1], "Intent classification on the test split (\\%).", "tab:clf"))
# T3 master comparison
mt = master_df.copy(); mt["f1ci"] = mt.apply(lambda r: f"{f1(r.f1)} [{f1(r.f1_ci_lo)}, {f1(r.f1_ci_hi)}]", axis=1)
open("paper/tab_master.tex", "w").write(tex_table(mt, ["detector", "precision", "recall", "f1ci", "false_alarm_rate", "same_turn_%"], ["Detector", "P", "R", "F1 [95\\% CI]", "FAR", "Same-turn"],
    [esc, f1, f1, esc, f1, lambda v: f"{v:.1f}"], "Drift detection on the test split (\\%). FAR = false-alarm rate; Same-turn = true drifts flagged on the turn they occur.", "tab:master", "lrrcrr"))
# T4 cost
open("paper/tab_cost.tex", "w").write(tex_table(cp.reset_index().head(8), ["turn", "per-turn comparator (ours)", "full re-classification", "cost ratio"], ["Turn", "Per-turn (words)", "Full re-class. (words)", "Ratio"],
    [lambda v: str(int(v)), lambda v: f"{v:.1f}", lambda v: f"{v:.1f}", lambda v: f"{v:.2f}$\\times$"], "Average words classified at each turn position.", "tab:cost"))
# T5 failure by drift type
open("paper/tab_failure.tex", "w").write(tex_table(rec_tab.reset_index(), ["drift_type", "n_drifts", "recall"], ["Drift type", "\\#", "Recall \\%"], [esc, lambda v: str(int(v)), lambda v: f"{v:.1f}"],
    "Recall of the primary detector by drift type.", "tab:fail", "lrr"))
# T6 window ablation
wd = win_df.copy()
open("paper/tab_window.tex", "w").write(tex_table(wd, ["window_k", "tau", "test_precision", "test_recall", "test_f1", "test_false_alarm_rate", "mean_latency_turns"], ["$k$", "$\\tau$", "P", "R", "F1", "FAR", "Lat."],
    [lambda v: str(int(v)), lambda v: f"{v:.2f}", f1, f1, f1, f1, lambda v: f"{v:.2f}"], "Comparison-window sweep (test).", "tab:win"))
# macros
g = lambda name: master_df.set_index("detector").loc[name]
prim, full, naive = g(PRIM), g("Full re-classification each turn (naive)"), g("Label comparator, naive (tau = 0)")
ov = lambda m, col: clf_df[(clf_df.model == m) & (clf_df.subset == "overall")][col].iloc[0]
mac = {"primF": f1(prim.f1), "primP": f1(prim.precision), "primR": f1(prim.recall), "primFAR": f1(prim.false_alarm_rate), "primSame": f"{prim['same_turn_%']:.1f}",
       "fullF": f1(full.f1), "naiveF": f1(naive.f1), "naiveFAR": f1(naive.false_alarm_rate), "bestModel": esc(BEST), "bestK": str(BEST_K), "bestTau": f"{TAU_FINAL:.2f}",
       "bestAcc": f1(ov(clf_df[clf_df.model.str.contains("DistilBERT|MiniLM|tuned", regex=True)].model.iloc[-1], "accuracy")),
       "nTest": f"{len(te2):,}", "nDlgTest": f"{te2.dlg_key.nunique():,}", "costRatio": f"{cp.loc[8, 'cost ratio']:.1f}"}
tA = tabA_df[tabA_df.detector.str.startswith("PRIMARY")].set_index("subset")
hy, ph, dd, ad, em = g("Hybrid (stacked) - extension"), g("Generic: Page-Hinkley"), g("Generic: DDM"), g("Generic: ADWIN-style"), g(f"Embedding distance [{EMB_NAME}]")
rt = rec_tab["recall"]; oc = cal_df.set_index("subset")["ECE_%"]
mac.update({"natF": f1(tA.loc["natural (MultiWOZ+SGD)", "f1"]), "synF": f1(tA.loc["synthetic (CLINC+Banking)", "f1"]),
            "natR": f1(tA.loc["natural (MultiWOZ+SGD)", "recall"]), "natFAR": f1(tA.loc["natural (MultiWOZ+SGD)", "false_alarm_rate"]),
            "hybF": f1(hy.f1), "hybP": f1(hy.precision), "hybR": f1(hy.recall), "hybFAR": f1(hy.false_alarm_rate),
            "phF": f1(ph.f1), "phR": f1(ph.recall), "ddmF": f1(dd.f1), "ddmR": f1(dd.recall), "adwinF": f1(ad.f1), "adwinR": f1(ad.recall), "embF": f1(em.f1), "embFAR": f1(em.false_alarm_rate),
            "fullSame": f"{full['same_turn_%']:.1f}", "fullFAR": f1(full.false_alarm_rate), "fullMiss": f"{full['missed_%']:.1f}", "naiveR": f1(naive.recall),
            "eceAll": f"{oc['overall']:.1f}", "eceNat": f"{oc['natural (MultiWOZ+SGD)']:.1f}",
            "recWithin": f"{rt['MultiWOZ within-domain']:.1f}", "recCross": f"{rt['MultiWOZ cross-domain']:.1f}",
            "faCurrent": f"{origin['...current turn misclassified (%)']:.1f}", "missSupp": f"{origin['...predicted correctly but gate/window suppressed (%)']:.1f}",
            "ontOut": f"{FA_OUT_ONT:.1f}", "msLR": f"{speed_df.iloc[0]['ms_per_message']:.1f}",
            "accNat": f1(clf_df[(clf_df.model == "TF-IDF + LR (tuned)") & clf_df.subset.str.startswith("natural")]["accuracy"].iloc[0]),
            "accSyn": f1(clf_df[(clf_df.model == "TF-IDF + LR (tuned)") & clf_df.subset.str.startswith("synthetic")]["accuracy"].iloc[0]),
            "nClasses": str(len(classes))})
_o = thr_df[(thr_df.model == BEST) & (thr_df["mode"] == "oracle") & (thr_df.detector == "gated: F1-optimal")].iloc[0]
_c = thr_df[(thr_df.model == BEST) & (thr_df["mode"] == "chained") & (thr_df.detector == "gated: F1-optimal")].iloc[0]
_f = thr_df[(thr_df.model == BEST) & (thr_df["mode"] == "chained") & (thr_df.detector == "gated: FAR<=10%")].iloc[0]
_m = ont_df[(ont_df.decoding.str.startswith("ontology")) & (ont_df.subset == "overall")].iloc[0]
mac.update({"oracleF": f1(_o.f1), "chainedF": f1(_c.f1), "farCapR": f1(_f.recall), "farCapF": f1(_f.f1), "farCapFAR": f1(_f.false_alarm_rate), "ontF": f1(_m.f1), "ontFAR": f1(_m.false_alarm_rate)})
open("paper/macros.tex", "w").write("\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in mac.items()))
print(open("paper/macros.tex").read())