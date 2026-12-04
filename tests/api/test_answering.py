"""Routing and grounded Q&A: specific questions get answered as asked, not
turned into a generic signal, and follow-ups keep their topic."""
import pytest

import api.main as m


@pytest.fixture
def llm(monkeypatch):
    calls = {"router": [], "qa": [], "search": []}

    def fake_text_call(system, user):
        if system == m.ROUTER_PROMPT:
            calls["router"].append(user)
            return calls.get("verdict", "question")
        calls["qa"].append((system, user))
        return "an answer"

    def fake_search(query, k=5, ticker=None):
        calls["search"].append((query, k, ticker))
        return [{"chunk_id": "c1", "section": "s", "text": "t"}]

    monkeypatch.setattr(m.client, "text_call", fake_text_call, raising=False)
    monkeypatch.setattr(m, "reranked_search", fake_search)
    return calls


def test_short_generic_buy_ask_skips_the_model_router(llm):
    assert m.route("should I buy this?") == "directional"
    assert llm["router"] == []


def test_long_message_with_a_specific_premise_goes_to_the_model_router(llm):
    msg = "should I buy NVDA after the recent hearings in congress?"
    assert len(msg.split()) > m.FAST_PATH_MAX_WORDS
    assert m.route(msg) == "question"  # fake router says "question"
    assert llm["router"] == [msg]


def test_model_router_can_still_say_directional_for_a_generic_long_ask(llm):
    llm["verdict"] = "directional"
    assert m.route("so overall what is your take on where this stock is heading from here") == "directional"


def test_router_prompt_sends_specific_premises_to_question():
    assert "specific" in m.ROUTER_PROMPT and "hearings" in m.ROUTER_PROMPT


def test_answer_prompt_requires_a_direct_answer_and_no_padding():
    s = m.QA_SYSTEM
    assert "directly" in s and "Never pad" in s and "cannot predict" in s


def test_answer_uses_more_excerpts_and_passes_the_company(llm):
    text, hits = m.answer_question("NVDA", "what was data center revenue?", [{"role": "user", "content": "what was data center revenue?"}])
    assert text == "an answer" and hits[0]["chunk_id"] == "c1"
    assert llm["search"] == [("what was data center revenue?", 8, "NVDA")]
    assert "COMPANY: NVDA" in llm["qa"][0][1]


def test_short_follow_up_is_searched_with_the_previous_question(llm):
    history = [{"role": "user", "content": "What was gross margin?"}, {"role": "assistant", "content": {"type": "answer"}},
               {"role": "user", "content": "and last quarter?"}]
    m.answer_question("AAPL", "and last quarter?", history)
    assert llm["search"][0][0] == "What was gross margin? and last quarter?"
    assert "EARLIER QUESTIONS" in llm["qa"][0][1] and "What was gross margin?" in llm["qa"][0][1]


def test_standalone_question_is_not_mixed_with_earlier_ones(llm):
    history = [{"role": "user", "content": "What was gross margin?"},
               {"role": "user", "content": "How much did the company return to shareholders this quarter?"}]
    m.answer_question("AAPL", "How much did the company return to shareholders this quarter?", history)
    assert llm["search"][0][0] == "How much did the company return to shareholders this quarter?"
