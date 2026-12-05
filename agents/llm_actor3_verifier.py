from __future__ import annotations

import json
import re
from typing import Optional

from agents.llm_client import get_client, get_model

HISTORY_WINDOW = 6
VALID_VERDICTS = {"correct", "partial", "incorrect"}


def _extract_json(text: Optional[str]):
    if not text:
        return None
    text = text.strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def _transcript(history: list[dict]) -> str:
    return "\n".join(
        f"{'teacher' if m['role'] == 'user' else 'student'}: {m['content']}"
        for m in history[-HISTORY_WINDOW:]
    )


class LLMActor3Verifier:
    def __init__(self, model: Optional[str] = None):
        self.client = get_client()
        self.model = model or get_model("VERIFIER_MODEL", "GPT OSS 120B")

    def _ask(self, system: str, prompt: str):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
        )
        return _extract_json(response.choices[0].message.content)

    def evaluate(self, topic: str, user_input: str, history: list[dict]):
        """Grade the latest explanation. Always returns verdict/score/feedback keys."""
        prompt = f"""Topic: "{topic}"

Student said:
"{user_input}"

Conversation:
{_transcript(history)}

Return ONLY:

{{
"verdict":"correct|partial|incorrect",
"score":0-100,
"feedback":"short feedback"
}}
"""
        parsed = self._ask("Evaluate accuracy. Return only JSON.", prompt)

        if not isinstance(parsed, dict):
            return {"verdict": "partial", "score": 50, "feedback": "Could not evaluate."}

        # Normalize: models sometimes return "Correct", omit keys, or send the score as a string.
        verdict = str(parsed.get("verdict", "partial")).strip().lower()
        if verdict not in VALID_VERDICTS:
            verdict = "partial"
        try:
            score = max(0, min(100, int(float(parsed.get("score", 50)))))
        except (TypeError, ValueError):
            score = 50

        return {
            "verdict": verdict,
            "score": score,
            "feedback": str(parsed.get("feedback", "")).strip() or "No feedback.",
        }

    def verify_conversation(self, history: list[dict], topic: str = ""):
        """Check the teacher's explanations in the recent conversation for factual errors.

        Returns {"is_truthful": True, "wrong": []} or {"is_truthful": False, "wrong": ["...", ...]}.
        Used by the Streamlit UI to show a warning under the reply.
        """
        if not history:
            return {"is_truthful": True, "wrong": []}

        prompt = f"""Topic: "{topic or 'unspecified'}"

Conversation between a teacher (the user) and a student:
{_transcript(history)}

Check ONLY the factual claims made by the teacher. Be lenient and good-faith:
simplifications are fine, only flag claims that are clearly wrong.

Return ONLY:
{{"is_truthful": true|false, "wrong": ["concise description of each wrong claim"]}}
"""
        parsed = self._ask("You are a lenient fact checker. Return only JSON.", prompt)

        if not isinstance(parsed, dict):
            # Fail open: never block the conversation because the verifier output was unparseable.
            return {"is_truthful": True, "wrong": []}

        wrong = parsed.get("wrong") or []
        if not isinstance(wrong, list):
            wrong = [str(wrong)]
        wrong = [str(w).strip() for w in wrong if str(w).strip()]

        is_truthful = parsed.get("is_truthful")
        if isinstance(is_truthful, str):
            is_truthful = is_truthful.strip().lower() == "true"
        if is_truthful is None:
            is_truthful = not wrong

        return {"is_truthful": bool(is_truthful) and not wrong, "wrong": wrong}
