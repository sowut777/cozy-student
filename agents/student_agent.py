from __future__ import annotations

from typing import Iterator, Optional

from agents.llm_client import get_client, get_model

# Bounded conversation memory: only the last N messages are sent back to the
# model, so token cost per turn stays flat instead of growing with the session.
HISTORY_WINDOW = 6


def _system_prompt(topic: str) -> str:
    return f"""
You are Cozy, a curious student.

You are learning:
{topic or "whatever the teacher wants to teach you"}

Rules:
- Never teach.
- Never give definitions.
- Ask questions.
- Be conversational.
- Maximum 3 sentences.
"""


def _verdict_instructions(verdict: Optional[str]) -> str:
    if verdict == "incorrect":
        return """
Their explanation may contain an error.

Do NOT correct them.

Ask a question that probes the questionable area.
"""
    if verdict == "partial":
        return """
React positively.

Ask about what is still missing.
"""
    return """
React as if you understood.
Go deeper.
"""


def _gap_instructions(next_gap: Optional[str]) -> str:
    if next_gap:
        return f'\nSteer naturally toward: "{next_gap}"'
    return """
Everything seems covered.
Ask one final deep why/what-if question.
"""


def build_student_prompt(user_input: str, next_gap: Optional[str], coverage: Optional[dict] = None) -> str:
    """Build the steered prompt used by the Streamlit UI (no correctness verdict available yet)."""
    prompt = f'The teacher said:\n"{user_input}"\n'

    coverage = coverage or {}
    if coverage.get("partial") and not coverage.get("covered"):
        prompt += _verdict_instructions("partial")
    else:
        prompt += _verdict_instructions(None)

    prompt += _gap_instructions(next_gap)
    return prompt


class StudentAgent:

    def __init__(self, model: Optional[str] = None):
        self.client = get_client()
        self.model = model or get_model("STUDENT_MODEL", "GPT OSS 20B")
        self.topic = ""
        self.history: list[dict] = []

    def set_topic(self, topic: str):
        self.topic = topic

    def _messages(self, user_prompt: str) -> list[dict]:
        return [
            {"role": "system", "content": _system_prompt(self.topic)},
            *self.history[-HISTORY_WINDOW:],
            {"role": "user", "content": user_prompt},
        ]

    def _remember(self, user_text: Optional[str], reply: str):
        if user_text:
            self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})

    def respond(self, user_input, correctness, next_gap):
        """Blocking response used by the CLI (main.py)."""
        user_prompt = f'The teacher said:\n"{user_input}"\n'
        user_prompt += _verdict_instructions((correctness or {}).get("verdict"))
        user_prompt += _gap_instructions(next_gap)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(user_prompt),
        )

        text = (response.choices[0].message.content or "").strip()
        self._remember(user_input, text)
        return text

    def respond_stream(self, prompt: str, user_text: Optional[str] = None) -> Iterator[str]:
        """Streaming response used by the Streamlit UI (app.py).

        `prompt` is the (possibly steered) instruction sent to the model.
        `user_text` is what the user actually typed; only that is stored in
        history, so internal steering instructions never leak into memory or
        into what the verifier sees.
        """
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt),
            stream=True,
        )

        parts: list[str] = []
        for chunk in stream:
            # Some OpenAI-compatible providers send keep-alive / usage chunks with no choices.
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                parts.append(delta)
                yield delta

        self._remember(user_text, "".join(parts).strip())

    def reset(self):
        self.history = []
        self.topic = ""
