"""Request and validate prompt revisions from a separate reviewer API."""

import json
import os
from pathlib import Path

from openai import OpenAI


REVIEW_PROMPT = Path(__file__).resolve().parent / "policy/templates/autoresearch_reviewer.txt"


def reviewer_from_environment() -> tuple[OpenAI, str]:
    key = os.environ.get("AUTORESEARCH_API_KEY")
    model = os.environ.get("AUTORESEARCH_MODEL")
    if not (key and model):
        raise ValueError("Set AUTORESEARCH_API_KEY and AUTORESEARCH_MODEL in props-factorization/.env or the shell")
    base_url = os.environ.get("AUTORESEARCH_BASE_URL") or "https://api.openai.com/v1"
    return OpenAI(api_key=key, base_url=base_url), model


def review_prompt(client, model: str, evidence: dict, stage_dir: Path) -> dict:
    instructions = REVIEW_PROMPT.read_text(encoding="utf-8").strip()
    user_message = json.dumps(evidence, separators=(",", ":"), allow_nan=False)
    correction = ""
    for attempt in range(1, 3):
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": instructions + correction},
                {"role": "user", "content": user_message},
            ],
        )
        raw = completion.choices[0].message.content or ""
        (stage_dir / f"review_reply_{attempt}.txt").write_text(raw, encoding="utf-8")
        content = raw.strip()
        if content.startswith("```") and content.endswith("```"):
            content = content.split("\n", 1)[-1][:-3].strip()
        try:
            response = json.loads(content)
        except json.JSONDecodeError:
            response = None
        if isinstance(response, dict):
            prompt = response.get("optimizer_prompt")
            rationale = response.get("rationale")
            if (isinstance(prompt, str) and 0 < len(prompt.strip()) <= 12000
                    and prompt.strip() != evidence["optimizer_prompt"]
                    and isinstance(rationale, str) and rationale.strip()):
                return {"optimizer_prompt": prompt.strip(), "rationale": rationale.strip()}
        correction = ("\nReturn valid JSON with changed, nonempty guidance of at most "
                      "12000 characters and a nonempty rationale.")
    raise ValueError(f"Reviewer did not return a valid prompt revision. See {stage_dir}")
