from __future__ import annotations

from collections.abc import Sequence

from dleak.io import Record


# Used by every prompt-based generation method and by the likelihood attack, which must rebuild
# the teacher's prompt exactly when it swaps a demonstration in or out.
def build_messages(
    instruction: str, demonstrations: Sequence[Record], label: str
) -> list[dict[str, str]]:
    user = f"Topic: {label.replace('_', ' ')}"
    if demonstrations:
        user += "\n\nExample messages:\n" + "\n".join(f"- {r.text}" for r in demonstrations)
    return [{"role": "system", "content": instruction}, {"role": "user", "content": user}]


# Used by the teacher and the scorer: the text the model continues from. Thinking is off, so the
# reply is the message itself.
def render(tokenizer, messages: list[dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
