# SpendSense — Transaction Categorisation & Insights

Categorises noisy bank-transaction narrations into **18 spend categories** and turns the predictions into
**personalised insights** a user would act on (recurring subscriptions, category spikes, likely duplicate charges).

**Stack:** PyTorch · Hugging Face Transformers · MLflow · Optuna · FastAPI · ONNX Runtime · Next.js

> 🚧 Under active development — see the roadmap below.

## Roadmap

- [x] Phase 0 — Project scaffold
- [ ] Phase 1 — Synthetic transaction generator (2M rows, noisy merchant strings)
- [ ] Phase 2 — TF-IDF + logistic-regression baseline
- [ ] Phase 3 — DistilBERT + tabular fusion model
- [ ] Phase 4 — Optuna tuning, MLflow tracking & model registry
- [ ] Phase 5 — Insights layer (subscriptions, spikes, duplicates)
- [ ] Phase 6 — FastAPI inference, ONNX export, dynamic batching
- [ ] Phase 7 — Drift monitoring & shadow-mode rollout
- [ ] Phase 8 — Deployment (HF Spaces API + Vercel dashboard)

## Architecture (planned)

```
 Vercel (Next.js dashboard)  ──HTTPS──▶  HF Spaces (FastAPI + ONNX Runtime)
                                             ├── categoriser (DistilBERT ⊕ tabular fusion, int8)
                                             ├── insights engine
                                             └── drift + shadow monitoring
 Training (Kaggle/Colab GPU) ──▶ MLflow tracking + registry ──▶ ONNX artefact
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```

## License

MIT
