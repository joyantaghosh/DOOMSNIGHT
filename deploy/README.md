# Render deployment

1. Publish the application changes including render.yaml and deploy/ to your GitHub repository. Do not commit data/, models/ or credentials.
2. In Render choose New Blueprint, connect the repository and select the branch containing render.yaml. Review the paid Pro instance before confirming.
3. Set HF_TOKEN in Render to a fine-grained Hugging Face token with read access to the private stellar-shivam/promptguard-rag dataset. Do not use a write token.
4. Deploy and check /api/health for status ok, model v2, device cpu and rag_count 2510. Open Playground and test Offline Demo before trying a provider.

The build verifies the model and both CSVs against deploy/assets.json. Run python deploy/assets.py from the repository root with the same token to prepare a clean checkout. Run python -m deploy.smoke to test CPU startup, log isolation, request limits, provider validation and offline inspection. The evaluation script separately needs the original private validation and test splits.

In public mode, visitors use their own keys for Gemini, OpenAI or Groq. The direct comparison sends prompts to the selected provider even if the guarded path blocks them. Avoid sensitive input. The public demo hides reference text and uses built-in dataset previews. Retrieval still scores the full corpus. Logs are in memory, isolated by browser cookie and reset on restart. The global and session limits are for a single-worker demo. Add managed abuse protection and authentication before production use.
