"""AI-facing language and tool contracts, tested at their consumer boundaries."""

from types import SimpleNamespace

from app.services.agent import ChatAgent, SEARCH_TOOL, TOOL_NAME
from app.services.retriever import Source
from app.services.vision import VisionClient


class MatchingRetriever:
    async def search(self, query, document_id=None, document_ids=None):
        if query != "efficiency" or document_id != "doc-1" or document_ids != ["doc-1"]:
            return []
        return [
            Source(
                document_id="doc-1",
                filename="physics.pdf",
                page=12,
                text="The measured efficiency is 47%.",
                score=0.9,
            )
        ]


class EmptyRetriever:
    async def search(self, query, document_id=None, document_ids=None):
        return []


class FakeCompletions:
    def __init__(self, required_prompt_text, response_text):
        self.required_prompt_text = required_prompt_text
        self.response_text = response_text

    async def create(self, **kwargs):
        prompt = kwargs["messages"][0]["content"][0]["text"]
        content = (
            self.response_text
            if self.required_prompt_text in prompt
            else "prompt contract missing"
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def make_vision_client(required_prompt_text, response_text):
    client = VisionClient("http://localhost/v1", "key", "vision-model")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=FakeCompletions(required_prompt_text, response_text)
        )
    )
    return client


def test_chat_prompt_follows_the_latest_users_language():
    agent = ChatAgent(object(), EmptyRetriever())

    system_message = agent._build_messages([], "Hello")[0]["content"]

    assert "Respond in the same language as the user's most recent message" in system_message
    assert "Never default to Portuguese or English" in system_message
    for fixed_language_rule in (
        "Responda sempre em português",
        "Always respond in Brazilian Portuguese",
        "Always respond in English",
    ):
        assert fixed_language_rule not in system_message


def test_search_tool_schema_uses_english_names():
    function = SEARCH_TOOL[0]["function"]
    properties = function["parameters"]["properties"]

    assert TOOL_NAME == "search_documents"
    assert function["name"] == "search_documents"
    assert set(properties) == {"query", "document_id"}
    assert function["parameters"]["required"] == ["query"]


def test_execute_tool_accepts_english_arguments_and_returns_sources(run):
    agent = ChatAgent(object(), MatchingRetriever())

    payload, sources = run(
        agent._execute_tool(
            {"arguments": '{"query": "efficiency", "document_id": "doc-1"}'},
            ["doc-1"],
        )
    )

    assert set(payload) == {"results", "total"}
    assert payload["total"] == 1
    assert payload["results"][0]["file"] == "physics.pdf"
    assert sources[0].page == 12


def test_execute_tool_reports_empty_results_in_english(run):
    agent = ChatAgent(object(), EmptyRetriever())

    payload, sources = run(agent._execute_tool({"arguments": '{"query": "missing"}'}, None))

    assert set(payload) == {"results", "total", "warning"}
    assert payload["results"] == []
    assert "No passages found" in payload["warning"]
    assert "Respond in the same language as the user's most recent message" in payload["warning"]
    assert sources == []


def test_figure_prompt_is_english_and_recognizes_the_empty_marker(run):
    client = make_vision_client("Respond in English", "NO_FIGURES")

    assert run(client.describe(b"png", "figures")) == ""


def test_transcription_prompt_preserves_the_original_language(run):
    client = make_vision_client("Never translate the source text", "Texto original sem tradução.")

    assert run(client.describe(b"png", "transcribe")) == "Texto original sem tradução."


def test_execute_tool_reports_malformed_json_in_english(run):
    agent = ChatAgent(object(), EmptyRetriever())

    payload, sources = run(agent._execute_tool({"arguments": "{bad json"}, None))

    assert payload == {"error": "Invalid tool arguments: malformed JSON. Try again."}
    assert sources == []


def test_execute_tool_reports_a_missing_query_in_english(run):
    agent = ChatAgent(object(), EmptyRetriever())

    payload, sources = run(agent._execute_tool({"arguments": "{}"}, None))

    assert payload == {"error": "The 'query' parameter must be a non-empty string."}
    assert sources == []
