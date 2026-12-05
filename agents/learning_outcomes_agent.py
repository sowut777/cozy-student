from __future__ import annotations

import json
import re
from typing import Optional

from agents.llm_client import get_client, get_model

SYSTEM_PROMPT = "You are a precise educational evaluator. Return only valid JSON."


def _norm(s) -> str:
    return " ".join(str(s).lower().split()).strip(" .-*")


def _extract_json(text: Optional[str]):
    if not text:
        return None
    text = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"[\[{][\s\S]*[\]}]", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


class LearningOutcomesAgent:
    def __init__(self, model: Optional[str] = None):
        self.client = get_client()
        self.model = model or get_model("OUTCOMES_MODEL", "GPT OSS 120B")
        self.topic = None
        self.outcomes = []
        self.coverage = {"covered": [], "partial": [], "missing": []}

    def generate_outcomes(self, topic: str):
        self.topic = topic

        prompt = f"""Generate 5-7 specific, testable learning outcomes for:
"{topic}"

Return ONLY a JSON array of short strings."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        parsed = _extract_json(response.choices[0].message.content)

        # De-duplicate and drop empty/non-string items so the mastery score can't exceed 100%.
        outcomes, seen = [], set()
        for item in parsed if isinstance(parsed, list) else []:
            text = str(item).strip()
            if text and _norm(text) not in seen:
                seen.add(_norm(text))
                outcomes.append(text)

        self.outcomes = outcomes
        self.coverage = {"covered": [], "partial": [], "missing": list(self.outcomes)}
        return self.outcomes

    def _normalize_coverage(self, parsed: dict) -> dict:
        """Map the model's answer back onto the exact outcome strings.

        Models often paraphrase, change case, or list an outcome in two buckets.
        Unknown strings are dropped, each outcome lands in exactly one bucket
        (covered > partial > missing), and anything unmentioned counts as missing.
        """
        lookup = {_norm(o): o for o in self.outcomes}

        def resolve(items):
            found = []
            for item in items if isinstance(items, list) else []:
                key = _norm(item)
                match = lookup.get(key) or next(
                    (o for k, o in lookup.items() if key and (key in k or k in key)), None
                )
                if match and match not in found:
                    found.append(match)
            return found

        covered = resolve(parsed.get("covered"))
        partial = [o for o in resolve(parsed.get("partial")) if o not in covered]
        missing = [o for o in self.outcomes if o not in covered and o not in partial]
        return {"covered": covered, "partial": partial, "missing": missing}

    def evaluate_coverage(self, full_explanation: str):
        if not self.outcomes:
            return self.coverage

        prompt = f"""Topic: "{self.topic}"

Learning outcomes:
{chr(10).join(f"- {o}" for o in self.outcomes)}

Student explanation:
"{full_explanation}"

Return ONLY:

{{"covered":[],"partial":[],"missing":[]}}

Use exact outcome strings.
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )

        parsed = _extract_json(response.choices[0].message.content)

        if isinstance(parsed, dict):
            self.coverage = self._normalize_coverage(parsed)

        return self.coverage

    def mastery_score(self):
        total = len(self.outcomes)
        if total == 0:
            return 0

        covered = len(self.coverage["covered"])
        partial = len(self.coverage["partial"])

        return max(0, min(100, round(((covered + partial * 0.5) / total) * 100)))

    def next_gap(self):
        return (self.coverage["missing"] or self.coverage["partial"] or [None])[0]

    def reset(self):
        self.topic = None
        self.outcomes = []
        self.coverage = {"covered": [], "partial": [], "missing": []}
