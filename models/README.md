# Model Checkpoints, Tokenizers & Recovery Manifest

This repository tracks lightweight learned ranker checkpoints, tokenizer/model configs, and full environment SHA-256 manifests directly in Git, while **excluding the four large neural model weight binaries (~1.81 GB total) and runtime `.pkl` state dumps** to avoid bloating the repository and exceeding GitHub file/LFS quotas.

---

## 1. Tracked Lightweight Checkpoints & Configs
- `models/checkpoints/ranknet.pt` (`6,037` bytes, SHA-256: `584cba8df8ed4f701b43e437f30cd27a363dcfac15b672547192e2e6b5c3403a`) — Trained RankNet pairwise neural ranker checkpoint.
- `models/checkpoints/v17_ranknet_optimizer.pt` (`12,701` bytes) — Version 17 RankNet Adam optimizer state dictionary.
- `models/sentiment_model/config.json`, `tokenizer.json`, `tokenizer_config.json` — Configuration and tokenizer files for `cardiffnlp/twitter-roberta-base-sentiment-latest`.
- `models/tokenizer/tokenizer.json`, `tokenizer_config.json` — Tokenizer files for `intfloat/e5-base-v2`.
- `models/environment_metadata/` — Authoritative `v17` & `v18` environment manifests and SHA-256 checksum manifests (`phase12_reproducibility_manifest.json`, `v17_environment.json`, `v17_manifest.json`, `v17_SHA256SUMS.json`, `v18_environment_manifest.json`, `v18_SHA256SUMS.json`).

---

## 2. Excluded Large Model Checkpoints (~1.81 GB)

The following four model weight binaries are **intentionally excluded from Git** (see `.gitignore`) and preserved in the local master archive (`MASTER_JOURNAL_REVISION_PROJECT/04_MODELS_AND_CHECKPOINTS/MODEL_WEIGHTS/`):

| Artifact | Original Version / Role | Size (bytes) | SHA-256 Checksum |
|---|---|---:|---|
| `e5_model.pt` | `intfloat/e5-base-v2` serialized encoder state (Version 17) | `438,012,030` | `d2f33b756d5738591d12b2ad697df5dc1ea67d35f3afe97c9b619c7c5310d02b` |
| `qenc.pt` | DPR query encoder state dict (`facebook/dpr-question_encoder-single-nq-base`) | `435,643,860` | `7956b532b0373bf866bd7477dffd304b6ca665704977d5c2882c6334a431a5d9` |
| `cenc.pt` | DPR context encoder state dict (`facebook/dpr-ctx_encoder-single-nq-base`) | `435,641,748` | `6b284d7a5fcdac2d423e5524d1bc466226d71558c587fe37d05e7f1c4d0c6e99` |
| `sentiment_model/model.safetensors` | `cardiffnlp/twitter-roberta-base-sentiment-latest` safetensors weights | `498,615,900` | `0eca4cde0bf5067aab6c5d90b3977775560a7a352586470eaa32a881f0173d7c` |

### Runtime Pickle Dumps Also Excluded
- `VERSION_17/experiment_variables.pkl`: `279,389,231` bytes, SHA-256: `b0254a03cad91dd1a4ca53e5106e04d9ec0d4e1afdb04753c07cbca07f090bb1`
- `VERSION_18/experiment_variables.pkl`: `340,434,824` bytes, SHA-256: `961b8f9d5b752f75a5e05899a1c730a312b9a91b2101a5b2fa109dc2ddfc9716`

---

## 3. Recovery & Verification Instructions

To restore the pretrained encoders from HuggingFace Hub (or verify local checkpoint copies from `MASTER_JOURNAL_REVISION_PROJECT`):

```python
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification

# Semantic bi-encoder (used for relevance filtering and semantic alignment)
e5_tokenizer = AutoTokenizer.from_pretrained("intfloat/e5-base-v2")
e5_model = AutoModel.from_pretrained("intfloat/e5-base-v2")

# RoBERTa sentiment classifier (used for Phase 9C & Phase 13B emotional engagement)
sent_tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest")
sent_model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment-latest")
```

To verify local `.pt` / `.safetensors` files restored from backup against the checksums above:

```powershell
Get-FileHash e5_model.pt, qenc.pt, cenc.pt, sentiment_model\model.safetensors -Algorithm SHA256
```
