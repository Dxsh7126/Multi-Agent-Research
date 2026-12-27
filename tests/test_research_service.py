
from unittest.mock import patch
from app.models.search import SearchResult, SearchResponse

from app.services.research_service import research_question


def test_research_question_success():

    # Create a fake search response.
    fake_search_response = SearchResponse(
        query="What is RAG?",
        results=[
            SearchResult(
                source_id="S001",
                title="Introduction to RAG",
                url="https://example.com/rag",
                snippet="RAG retrieves external information.",
                score=0.95
            )
        ]
    )

    # Mock the web search function.
    with patch(
        "app.services.research_service.search_web",
        return_value=fake_search_response
    ) as mock_search:

        # Mock the Groq generation service.
        with patch(
            "app.services.research_service.generate_for_agent",
            return_value=(
                "RAG retrieves information [S001]."
            )
        ) as mock_llm:

            # Execute our research workflow.
            result = research_question(
                query="What is RAG?",
                llm_api_key="dummy-groq-key",
                search_api_key="dummy-tavily-key",
                max_results=3
            )

            # Verify the generated report.
            assert result.report == (
                "RAG retrieves information [S001]."
            )

            # Verify the source metadata.
            assert len(result.sources) == 1
            assert result.sources[0].source_id == "S001"

            # Verify the configured model.
            assert result.model == "openai/gpt-oss-20b"

            # Verify the search tool was called correctly.
            mock_search.assert_called_once_with(
                query="What is RAG?",
                api_key="dummy-tavily-key",
                max_results=3,
                search_depth="basic"
            )

            # Verify that the LLM was called.
            mock_llm.assert_called_once()

            # Inspect the actual prompt sent to the LLM.
            prompt = mock_llm.call_args.kwargs["prompt"]

            # Verify that retrieved evidence was included.
            assert "S001" in prompt
            assert "RAG retrieves external information." in prompt

            # Confirm that the prompt explicitly requires inline citations.
            assert "CITATION REQUIREMENTS" in prompt

            # Confirm the expected citation format is demonstrated.
            assert "[S001]" in prompt

            # Confirm the prompt forbids invented citation identifiers.
            assert "Never invent source IDs" in prompt


def test_research_question_no_sources():

    # Simulate a search that returns no results.
    empty_response = SearchResponse(
        query="Unknown topic",
        results=[]
    )

    # Mock search and generation.
    with patch(
        "app.services.research_service.search_web",
        return_value=empty_response
    ):
        with patch(
            "app.services.research_service.generate_for_agent"
        ) as mock_llm:

            # Verify that missing evidence raises an error.
            try:
                research_question(
                    query="Unknown topic",
                    llm_api_key="dummy-groq-key",
                    search_api_key="dummy-tavily-key"
                )

            except ValueError as error:
                assert "No search results" in str(error)

            else:
                raise AssertionError(
                    "Expected ValueError for empty search results."
                )

            # No LLM call should occur without evidence.
            mock_llm.assert_not_called()
