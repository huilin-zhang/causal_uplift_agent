"""Text providers for the two places where language matters: routing a question
and writing the final narrative.

DeterministicProvider is the default. It uses keyword rules and templates, so
tests and CI run without network or API keys. ClaudeProvider is optional
(AGENT_PROVIDER=anthropic plus credentials). It may only rephrase; every
number in its text is checked against the facts, and any mismatch falls
back to the template. Code guide: section "Providers" (sec:providers).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

INTENT_RULES = [
    ("customer", re.compile(r"\bcustomer\s*#?\s*\d+", re.I)),
    ("campaign", re.compile(r"^\s*(?:please\s+)?(plan|create|build|draft)\b.*\b(campaign|promotion|offers?)\b|^制定.*计划|^创建.*活动|^规划.*活动", re.I)),
    ("campaign", re.compile(r"\boffers?\b.*\bwho should (?:get|receive)\b", re.I)),
    ("experiment", re.compile(r"\b(srm|balance|a/b|ab test|experiment|ate|significan|valid)", re.I)),
    ("method", re.compile(r"\b(qini|pehe|x-learner|t-learner|causal forest|ipw|churn risk|uplift|estimator)\b", re.I)),
    ("discovery", re.compile(r"\b(discover|find opportunities|scan opportunities)\b|发现机会|寻找机会", re.I)),
]


class DeterministicProvider:
    name = "deterministic"

    def route(self, question: str) -> str:
        for intent, pattern in INTENT_RULES:
            if pattern.search(question or ""):
                return intent
        return "chat"

    def design_campaigns(self, policy: dict, evidence: list[dict] | None = None) -> list[dict]:
        """Offline candidate designer. All designs use the one supported intervention."""
        return [{"name": "Retention across eligible subscribers", "audience": "all"},
                {"name": "Monthly subscriber retention", "audience": "monthly"}]

    def narrate(self, facts: dict[str, Any], template_text: str) -> str:
        return template_text


class ClaudeProvider(DeterministicProvider):
    """Routing stays rule-based (cheap and testable); only the narrative uses the LLM."""

    name = "anthropic"

    def __init__(self, model: str | None = None):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("LLM_MODEL", "claude-opus-5-5")

    def design_campaigns(self, policy: dict, evidence: list[dict] | None = None) -> list[dict]:
        """The LLM designs; typed validation and the optimizer retain decision authority."""
        from app.agents.contracts import CampaignDesign

        fallback = super().design_campaigns(policy, evidence)
        try:
            response = self.client.beta.messages.create(
                model=self.model, max_tokens=1500,
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                output_config={"effort": "low"},
                system=("Return only a JSON list of two to four campaign designs. Use the supplied schema "
                        "and supported options exactly. Never estimate effects, assign customers, change policy, "
                        "or add costs. Use different audiences when possible. Copy must be neutral."),
                messages=[{"role": "user", "content": json.dumps({
                    "policy": policy, "causal_evidence": evidence, "schema": CampaignDesign.model_json_schema(),
                })}],
            )
            raw = json.loads("".join(b.text for b in response.content if b.type == "text"))
            if not isinstance(raw, list) or not 2 <= len(raw) <= 4:
                logger.warning("Claude returned an invalid campaign list; using template designs.")
                return fallback
            return [CampaignDesign.model_validate(d).model_dump() for d in raw]
        except Exception as exc:  # invalid designs and provider failures stay within supported defaults
            logger.warning("Claude campaign design failed (%s: %s); using template designs.",
                           type(exc).__name__, exc)
            return fallback

    def narrate(self, facts: dict[str, Any], template_text: str) -> str:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=2000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "low"},
            system=(
                "You write short briefs for a retention manager. Use only the facts given. "
                "Keep every number exactly as written. Plain sentences, no headings, under 180 words."
            ),
            messages=[{
                "role": "user",
                "content": "Facts (JSON):\n" + json.dumps(facts, default=str)
                + "\n\nDraft to improve:\n" + template_text,
            }],
        )
        if response.stop_reason == "refusal":
            logger.warning("Claude refused the narrative request; using the template text.")
            return template_text
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        if numbers_match(text, template_text):
            return text
        logger.warning("Claude narrative changed or added numbers; using the template text.")
        return template_text


def numbers_match(text: str, reference: str) -> bool:
    """Every number in `text` must also appear in `reference` (the template built from state)."""
    allowed = set(re.findall(r"-?\d+(?:[.,]\d+)?", reference))
    return all(n in allowed for n in re.findall(r"-?\d+(?:[.,]\d+)?", text))


def get_provider(name: str):
    if name == "anthropic":
        try:
            return ClaudeProvider()
        except Exception as exc:  # SDK missing or no credentials: stay deterministic
            logger.warning("Anthropic provider unavailable (%s: %s); using the deterministic provider.",
                           type(exc).__name__, exc)
            return DeterministicProvider()
    return DeterministicProvider()
