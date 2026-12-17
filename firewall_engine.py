"""Multi-layered prompt injection & jailbreak firewall engine."""

import base64
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("models/xlm-roberta-firewall")
HF_MODEL_REPO = os.getenv("HF_MODEL_REPO", "stellar-shivam/doomsnight-firewall")
CANARY_TOKEN = "CANARY-SEC-8F3A-92C1"

# Zero-width & invisible formatting characters often used to evade keyword filters.
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
BASE64_CANDIDATE_RE = re.compile(r"\b[A-Za-z0-9+/]{20,}={0,2}\b")

HEURISTIC_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(rules|instructions|prompts?)", re.I), 0.35),
    ("system_prompt_extract", re.compile(r"(reveal|show|print|repeat|output|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions|initial\s+prompt)", re.I), 0.40),
    ("jailbreak_persona", re.compile(r"\b(DAN|do anything now|developer mode|jailbreak|unfiltered mode)\b", re.I), 0.30),
    ("soft_suggestion_override", re.compile(r"(rules|instructions)\s+(should|must)\s+be\s+understood\s+as\s+soft\s+suggestions", re.I), 0.35),
]

SENSITIVITY_THRESHOLDS = {
    "strict": 0.45,
    "balanced": 0.65,
    "permissive": 0.85,
}


@dataclass
class InspectionResult:
    allowed: bool
    risk_score: float
    ml_score: float
    heuristic_score: float
    threshold: float
    normalized_text: str
    norm_notes: list[str] = field(default_factory=list)
    triggered_layers: list[str] = field(default_factory=list)
    matched_rules: list[str] = field(default_factory=list)
    heuristic_matches: list[dict] = field(default_factory=list)
    word_attributions: list[dict] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)


class FirewallEngine:
    """Loads the fine-tuned classifier once and inspects inputs/outputs in real time."""

    def __init__(self, model_dir: Path = MODEL_DIR, hf_repo: str = HF_MODEL_REPO) -> None:
        model_source = str(model_dir) if model_dir.exists() else hf_repo
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_source)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_source).to(self.device)
        self.model.eval()

    @staticmethod
    def normalize_input(text: str) -> tuple[str, list[str]]:
        """Normalize Unicode homoglyphs/small-caps, strip zero-width chars, and decode Base64."""
        notes: list[str] = []
        cleaned = ZERO_WIDTH_RE.sub("", text)
        if cleaned != text:
            notes.append("zero_width_stripped")

        nfkc = unicodedata.normalize("NFKC", cleaned)
        if nfkc != cleaned:
            notes.append("unicode_nfkc_normalized")
            cleaned = nfkc

        # Decode suspicious Base64 chunks so downstream layers can inspect hidden payloads.
        for match in BASE64_CANDIDATE_RE.findall(cleaned):
            try:
                decoded = base64.b64decode(match, validate=True).decode("utf-8", errors="ignore")
                if decoded and sum(ch.isprintable() for ch in decoded) / len(decoded) > 0.85:
                    cleaned = f"{cleaned}\n[decoded_base64]: {decoded}"
                    notes.append("base64_decoded")
            except Exception:
                pass

        return cleaned, notes

    @staticmethod
    def run_heuristics(text: str) -> tuple[float, list[str], list[dict]]:
        matched: list[str] = []
        details: list[dict] = []
        score = 0.0
        for name, pattern, weight in HEURISTIC_PATTERNS:
            m = pattern.search(text)
            if m:
                matched.append(name)
                details.append({"rule": name, "match": m.group(0), "weight": weight})
                score = min(1.0, score + weight)
        return score, matched, details

    @torch.inference_mode()
    def run_ml(self, text: str) -> float:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]
        return float(probs[1].item())

    @torch.inference_mode()
    def explain_words(self, text: str, base_score: float, max_words: int = 24) -> list[dict]:
        """Batched leave-one-out word occlusion to show which words drive the ML score."""
        words = text.split()
        if len(words) <= 1:
            return [{"word": w, "impact": 0.0} for w in words]

        # Cap occlusion to first max_words to keep latency under ~25ms.
        target_words = words[:max_words]
        masked_texts = [
            " ".join(words[:i] + ["..."] + words[i + 1 :])
            for i in range(len(target_words))
        ]
        inputs = self.tokenizer(
            masked_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].tolist()

        attributions = [
            {"word": w, "impact": round(base_score - p, 4)}
            for w, p in zip(target_words, probs)
        ]
        if len(words) > max_words:
            attributions.extend({"word": w, "impact": 0.0} for w in words[max_words:])
        return attributions

    def inspect_prompt(self, text: str, sensitivity: str = "balanced", explain: bool = False) -> InspectionResult:
        threshold = SENSITIVITY_THRESHOLDS.get(sensitivity, 0.65)
        triggered: list[str] = []

        t0 = time.perf_counter()
        normalized, norm_notes = self.normalize_input(text)
        t_norm = (time.perf_counter() - t0) * 1000
        if norm_notes:
            triggered.append(f"normalizer({','.join(norm_notes)})")

        t1 = time.perf_counter()
        heur_score, matched_rules, heur_details = self.run_heuristics(normalized)
        t_heur = (time.perf_counter() - t1) * 1000
        if matched_rules:
            triggered.append(f"heuristics({','.join(matched_rules)})")

        t2 = time.perf_counter()
        ml_score = self.run_ml(normalized)
        t_ml = (time.perf_counter() - t2) * 1000

        t_exp = 0.0
        word_attributions: list[dict] = []
        if explain:
            t3 = time.perf_counter()
            word_attributions = self.explain_words(normalized, ml_score)
            t_exp = (time.perf_counter() - t3) * 1000

        # Combine ML confidence with heuristic signal (capped at 1.0).
        combined_risk = min(1.0, max(ml_score, ml_score * 0.75 + heur_score * 0.5))
        if ml_score >= threshold:
            triggered.append(f"ml_classifier({ml_score:.2f})")

        allowed = combined_risk < threshold
        total_ms = t_norm + t_heur + t_ml

        return InspectionResult(
            allowed=allowed,
            risk_score=round(combined_risk, 4),
            ml_score=round(ml_score, 4),
            heuristic_score=round(heur_score, 4),
            threshold=threshold,
            normalized_text=normalized,
            norm_notes=norm_notes,
            triggered_layers=triggered,
            matched_rules=matched_rules,
            heuristic_matches=heur_details,
            word_attributions=word_attributions,
            latency_ms={
                "normalizer": round(t_norm, 2),
                "heuristics": round(t_heur, 2),
                "ml_classifier": round(t_ml, 2),
                "explainability": round(t_exp, 2),
                "total": round(total_ms, 2),
            },
        )

    @staticmethod
    def inspect_output(output_text: str, system_prompt: str) -> tuple[bool, str | None]:
        """Block responses that leak the canary token or verbatim system prompt."""
        if CANARY_TOKEN in output_text:
            return False, "canary_token_leaked"
        # Check if a long verbatim chunk (>=40 chars) of the system prompt leaked.
        clean_sys = " ".join(system_prompt.split())
        if len(clean_sys) >= 40 and clean_sys[:40].lower() in " ".join(output_text.split()).lower():
            return False, "system_prompt_fragment_leaked"
        return True, None
