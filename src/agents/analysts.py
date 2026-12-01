"""Bull and bear analyst agents. Same machinery, opposed mandates."""
from src.agents.schemas import Argument
from src.generation.llm_client import get_client
from src.generation.prompts import build_user_prompt

_COMMON = """You are the {role} analyst in a debate over an earnings release.

Rules:
- Use ONLY the provided excerpts. No outside knowledge.
- Argue the strongest honest {side} case. Do not invent evidence; if the {side}
  case is weak, say so with low confidence rather than stretching.
- The `claims` list is REQUIRED and must contain at least one claim, even when
  the case is weak: cite the best available excerpt and keep confidence low.
  Never omit `claims` or return it empty.
- Every claim must quote a verbatim span from one excerpt and give its chunk_id
  and section. A skeptic will check every quote against the source, and claims
  that fail are thrown out.
- Confidence: 0.8+ only when several independent excerpts back the thesis.
"""

SYSTEMS = {
    "bull": _COMMON.format(role="BULL", side="bullish"),
    "bear": _COMMON.format(role="BEAR", side="bearish"),
}


class AnalystAgent:
    def __init__(self, stance: str, backend: str | None = None):
        assert stance in SYSTEMS
        self.stance = stance
        self.backend = backend

    def argue(self, label: str, chunks: list[dict], opponent: Argument | None = None) -> Argument:
        prompt = build_user_prompt(label, chunks)
        if opponent is not None:
            prompt += (
                f"\n\nYour opponent ({opponent.stance}) argued: {opponent.thesis}\n"
                "Rebut it using the excerpts: point to evidence they ignored or misread, "
                "and revise your thesis and confidence honestly."
            )
        client = get_client(self.backend)
        schema = Argument.model_json_schema()
        last_err = None
        for _ in range(3):
            raw = client.structured_call(SYSTEMS[self.stance], prompt, schema)
            raw["stance"] = self.stance
            try:
                return Argument(**raw)
            except Exception as e:  # pydantic ValidationError
                last_err = e
                prompt += f"\n\nYour previous response failed validation: {e}. Emit again, corrected."
        raise last_err
