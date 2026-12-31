# SpendSense — Transaction Categorisation & Insights

Categorises noisy bank-transaction narrations into **18 spend categories** and turns the predictions into
**personalised insights** a user would act on (recurring subscriptions, category spikes, likely duplicate charges).

**Stack:** PyTorch · Hugging Face Transformers · MLflow · Optuna · FastAPI · ONNX Runtime · Next.js

> 🚧 Under active development — see the roadmap below.

## Roadmap

- [x] Phase 0 — Project scaffold
- [x] Phase 1 — Synthetic transaction generator (2M rows, noisy merchant strings) — see [docs/DATA.md](docs/DATA.md)
- [x] Phase 2 — TF-IDF + logistic-regression baseline (test macro-F1 0.952) — see [docs/BASELINE.md](docs/BASELINE.md)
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

# generate the 2M-transaction dataset (~50 s) -> data/raw/
python -m spendsense.data.generator --workers 4

# train the baseline (~4 min) -> artifacts/baseline/, reports/baseline.json
python -m spendsense.models.baseline --workers 3
```

Sample narrations (from [`data_samples/transactions_sample.csv`](data_samples/transactions_sample.csv)):

| narration | channel | amount | category |
|---|---|---:|---|
| `UPI-KIRANAKART TECHNOLOGIES-kiranakar@apl-KKBK0104774-313897243052-paid via app` | UPI | 265.00 | groceries |
| `ACH/RELIANCE JIO/124129398861` | AUTOPAY | 299.00 | telecom |
| `IPAY/HTST  T NAGAR/241727086` | CARD_ONLINE | 499.00 | subscriptions |
| `UPI/651036370934/order/billdeskin@okaxis/CNRB` | UPI | 2985.00 | travel |
| `POS 4821XXXXXXXX6372 golden opticals ernakulam` | POS | 1246.00 | shopping_retail |

## License

MIT
