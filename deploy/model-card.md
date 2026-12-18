---
library_name: transformers
pipeline_tag: text-classification
base_model: FacebookAI/xlm-roberta-base
---
# PromptGuard V2

Team Doomatrix's hackathon classifier for multilingual prompt injection detection.
Load with AutoTokenizer and AutoModelForSequenceClassification. Class 0 means
SAFE and class 1 means MALICIOUS. Inputs are truncated to 512 tokens.
This is a classifier, not a chat model. Its predictions may be wrong, especially
for unfamiliar languages or attacks. Do not rely on it as the sole security control.

The PromptGuard application also combines rules and retrieval scores. The
retrieval corpus is separate from this release. No training records are included.
