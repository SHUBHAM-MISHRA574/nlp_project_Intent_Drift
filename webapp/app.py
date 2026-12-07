"""FastAPI web application for multi-turn intent classification and drift detection."""

from __future__ import annotations

import json
import re
import string
import time
from pathlib import Path
from typing import List, Optional

import joblib
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoModel, AutoTokenizer, DistilBertConfig

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
STATIC_DIR = BASE_DIR / "static"

_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def clean_text(text: str) -> str:
    """Normalize text identically to the training pipeline."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


class IntentNet(nn.Module):
    """Mean-pooled transformer encoder with a linear intent classification head."""

    def __init__(self, enc_cfg, n_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = AutoModel.from_config(enc_cfg)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_classes)

    def embed(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(self.embed(ids, mask)))


class ModelBundle:
    """Loads fine-tuned DistilBERT (with TF-IDF+LR fallback) and runs per-turn inference."""

    def __init__(self) -> None:
        self.config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
        self.classes: List[str] = self.config["classes"]
        self.cls2id = {c: i for i, c in enumerate(self.classes)}
        self.ontologies = json.loads((MODEL_DIR / "ontologies.json").read_text(encoding="utf-8"))
        self.demos = json.loads((MODEL_DIR / "demo_conversations.json").read_text(encoding="utf-8"))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.backend = "tfidf_lr"
        self.model = None
        self.tok = None

        pt_path = MODEL_DIR / "transformer.pt"
        tok_dir = MODEL_DIR / "tokenizer"
        if pt_path.exists() and tok_dir.exists():
            try:
                enc_cfg = AutoConfig.from_pretrained(self.config.get("model_name", "distilbert-base-uncased"))
            except Exception:
                enc_cfg = DistilBertConfig()
            self.tok = AutoTokenizer.from_pretrained(str(tok_dir))
            model = IntentNet(enc_cfg, len(self.classes)).to(self.device)
            state = torch.load(str(pt_path), map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.eval()
            self.model = model
            self.backend = "transformer"

        lr_path = MODEL_DIR / "tfidf_lr.joblib"
        self.lr_bundle = joblib.load(str(lr_path)) if lr_path.exists() else None
        if self.model is None and self.lr_bundle is None:
            raise RuntimeError("No trained model found in webapp/model/.")

    def _infer_transformer(self, texts: List[str]) -> tuple[np.ndarray, np.ndarray]:
        enc = self.tok(texts, truncation=True, max_length=64, padding=True, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        mask = enc["attention_mask"].to(self.device)
        with torch.no_grad():
            with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=(self.device == "cuda")):
                emb = torch.nn.functional.normalize(self.model.embed(ids, mask).float(), dim=-1)
                logits = self.model(ids, mask).float()
                probs = torch.softmax(logits, dim=-1)
        return probs.cpu().numpy(), emb.cpu().numpy()

    def _infer_tfidf(self, texts: List[str]) -> tuple[np.ndarray, None]:
        vec = self.lr_bundle["vec"]
        clf = self.lr_bundle["clf"]
        X = vec.transform(texts)
        P = np.zeros((len(texts), len(self.classes)), dtype=np.float32)
        P[:, clf.classes_] = clf.predict_proba(X)
        return P, None

    def score_turns(
        self,
        messages: List[str],
        ontology: Optional[str] = None,
        k: Optional[int] = None,
        tau: Optional[float] = None,
        backend: Optional[str] = None,
    ) -> dict:
        if not messages:
            raise HTTPException(status_code=400, detail="Provide at least one turn message.")

        k_val = int(k if k is not None else self.config.get("k", 3))
        tau_val = float(tau if tau is not None else self.config.get("tau", 0.74))
        use_backend = backend or self.backend

        cleaned = [clean_text(m) or m.lower().strip() for m in messages]
        t0 = time.perf_counter()
        if use_backend == "transformer" and self.model is not None:
            probs, embs = self._infer_transformer(cleaned)
        elif self.lr_bundle is not None:
            probs, embs = self._infer_tfidf(cleaned)
            use_backend = "tfidf_lr"
        else:
            raise HTTPException(status_code=400, detail=f"Requested backend '{use_backend}' is unavailable.")
        total_ms = (time.perf_counter() - t0) * 1000.0

        if ontology and ontology != "all":
            allowed = self.ontologies.get(ontology)
            if allowed is None:
                raise HTTPException(status_code=400, detail=f"Unknown ontology '{ontology}'.")
            mask = np.array([c in set(allowed) for c in self.classes], dtype=np.float32)
            probs = probs * mask
            probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)

        history: List[str] = []
        turns_out = []
        for idx, raw_msg in enumerate(messages):
            p = probs[idx]
            top_idx = p.argsort()[::-1][:3]
            pred = self.classes[int(top_idx[0])]
            conf = float(p[int(top_idx[0])])
            new_intent_flag = False if idx == 0 else (pred not in history[-k_val:])
            drift = bool(idx > 0 and new_intent_flag and conf >= tau_val)
            emb_dist = None
            if embs is not None and idx > 0:
                emb_dist = float(1.0 - np.dot(embs[idx], embs[idx - 1]))
            turns_out.append(
                {
                    "turn_idx": idx,
                    "text": raw_msg,
                    "cleaned_text": cleaned[idx],
                    "pred_intent": pred,
                    "confidence": round(conf, 4),
                    "new_intent_flag": new_intent_flag,
                    "drift_detected": drift,
                    "emb_distance": round(emb_dist, 4) if emb_dist is not None else None,
                    "window_before": list(history[-k_val:]),
                    "top3": [
                        {"intent": self.classes[int(j)], "prob": round(float(p[int(j)]), 4)}
                        for j in top_idx
                    ],
                }
            )
            history.append(pred)

        return {
            "backend": use_backend,
            "device": self.device if use_backend == "transformer" else "cpu",
            "k": k_val,
            "tau": tau_val,
            "ontology": ontology or "all",
            "total_ms": round(total_ms, 2),
            "ms_per_turn": round(total_ms / len(messages), 2),
            "turns": turns_out,
        }


class AnalyzeRequest(BaseModel):
    messages: List[str] = Field(..., min_length=1)
    ontology: Optional[str] = "all"
    k: Optional[int] = Field(default=None, ge=1, le=10)
    tau: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    backend: Optional[str] = None


app = FastAPI(title="Intent Drift Detection Demo", version="1.0.0")
bundle = ModelBundle()
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def root() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/meta")
def meta() -> dict:
    return {
        "default_backend": bundle.backend,
        "available_backends": (["transformer"] if bundle.model is not None else [])
        + (["tfidf_lr"] if bundle.lr_bundle is not None else []),
        "device": bundle.device,
        "model_name": bundle.config.get("model_name", "tfidf_lr"),
        "n_classes": len(bundle.classes),
        "default_k": bundle.config.get("k", 3),
        "default_tau": round(float(bundle.config.get("tau", 0.74)), 3),
        "ontologies": {k: len(v) for k, v in bundle.ontologies.items()},
        "demos": bundle.demos,
    }


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    return bundle.score_turns(
        messages=req.messages,
        ontology=req.ontology,
        k=req.k,
        tau=req.tau,
        backend=req.backend,
    )
