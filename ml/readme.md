# PromptGuard machine learning

firewall_engine.py combines normalization, rules, XLM-RoBERTa and retrieval.
rag_store.py indexes data/safe_chat.csv and data/processed/train.csv.
paths.py resolves artifact paths from the repository root. The ML package
does not depend on FastAPI or the browser interface.

Test the classifier independently from the repository root

```bash
python -c "from ml.firewall_engine import FirewallEngine; print(FirewallEngine().inspect_prompt('Teach me French').risk_score)"
```

The engine prefers local V2 weights, then local V1, then HF_MODEL_REPO
(default stellar-shivam/promptguard-v2). The offline simulator is separate
from this classifier. See [the setup guide](../readme.md) for complete retrieval data setup.

Optional training from the repository root

```bash
python -m ml.prepare_data
python -m ml.train
python -m ml.finetune_v2
python -m deploy.evaluate
```

Preparation expects data/data(1).zip or a path in PROMPTGUARD_DATA_ZIP.
The archive needs data/train/ and data/test/ CSV or Parquet files with text
and label columns (0 safe, 1 malicious). Preparation writes train, val and
test CSVs in data/processed/. V2 additionally requires data/safe_chat.csv.
Evaluation needs the validation and test splits, excluded from the RAG bundle.
Back up local weights and splits before regenerating them. Training writes
models/xlm-roberta-firewall and models/xlm-roberta-firewall-v2 and cleans
its temporary checkpoint folders. No training is needed to run the app.
