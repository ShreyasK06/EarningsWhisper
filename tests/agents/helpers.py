from src.agents.schemas import Argument
from src.generation.schema import SupportingClaim


class FakeClient:
    """structured_call returns queued responses (dict or Exception) in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def structured_call(self, system, user, schema):
        self.calls.append((system, user))
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return dict(r)


def claim(text="Revenue grew 20% year over year", chunk_id="c1", section="MD&A"):
    return SupportingClaim(text=text, chunk_id=chunk_id, section=section)


def arg(stance="bull", thesis="t", confidence=0.6, claims=None):
    return Argument(stance=stance, thesis=thesis, confidence=confidence,
                    claims=claims or [claim()])


def arg_dict(thesis="t", claims=None, confidence=0.6):
    return {"thesis": thesis, "confidence": confidence,
            "claims": [c if isinstance(c, dict) else c.model_dump() for c in (claims or [claim()])]}


CHUNKS = [
    {"chunk_id": "c1", "section": "MD&A", "text": "Revenue grew 20% year over year, driven by cloud."},
    {"chunk_id": "c2", "section": "Outlook", "text": "We expect margins to compress next quarter."},
]
