"""Removed from tests/test_llm_plugins.py when the campaign agent graph was archived.

The same checks now run against the round Explainer in tests/test_llm_plugins.py.
"""



def test_rag_agent_skips_retrieval_when_plugins_are_off():
    out = run_rag_agent({"question": "Explain Qini", "intent": "method", "trace": []},
                        _Deps(load_plugins(_settings([]))))
    assert out["knowledge"] == [] and "no LLM plugin" in out["trace"][-1]


def test_rag_agent_uses_any_registered_plugin():
    class Fixed:
        name = "fixed"

        def __init__(self, settings):
            pass

        def retrieve(self, query, k):
            return [Passage(text="Fixed passage.", citation="fixed > one", score=1.0, plugin=self.name)]

    register_plugin("fixed", Fixed)
    out = run_rag_agent({"question": "anything", "intent": "method", "trace": []},
                        _Deps(load_plugins(_settings(["fixed", "rag"]))))
    assert out["knowledge"][0]["citation"] == "fixed > one"
