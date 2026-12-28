
from unittest.mock import patch
from app.models.search import SearchResult, SearchResponse

from app.services.research_service import research_question
from app.models.evidence import ResearchEvidence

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
            prompt = mock_llm.call_args.args[1]

            # Verify that retrieved evidence was included.
            assert "S001" in prompt
            assert "RAG retrieves external information." in prompt

            # Confirm that the prompt explicitly requires inline citations.
            assert "CITATION REQUIREMENTS" in prompt

            # Confirm the expected citation format is demonstrated.
            assert "[S001]" in prompt

            # Confirm the prompt forbids invented citation identifiers.
            assert "Never invent source IDs" in prompt
def test_research_returns_insufficient_evidence_without_llm():

    # Simulate a search returning no results.
    search_response = SearchResponse(
        query="Unanswerable question",
        results=[],
    )

    # Replace external API calls with controlled responses.
    with (
        patch(
            "app.services.research_service.search_web",
            return_value=search_response,
        ),
        patch(
            "app.services.research_service.prepare_evidence",
            return_value=[],
        ),
        patch(
            "app.services.research_service.generate_for_agent",
        ) as mock_generate,
    ):

        # Execute the research pipeline.
        result = research_question(
            query="Unanswerable question",
            llm_api_key="test-provider-key",
            search_api_key="test-search-key",
        )

    # Groq must not be called.
    mock_generate.assert_not_called()

    # Verify the explicit research status.
    assert result.status == "insufficient_evidence"

    # No retries should occur.
    assert result.retries_used == 0

    # No sources were available.
    assert result.sources == []

    # The evaluation should flag insufficient evidence.
    assert result.evaluation.insufficient_evidence is True

    
def test_research_service_retries_invalid_citations():
    """
    Verify the complete research service retries once
    when the first generated report has no citations.
    """

    # Create one simulated search result.
    search_response = SearchResponse(
        query="Example research question",
        results=[
            SearchResult(
                source_id="S001",
                title="Example Article",
                url="https://example.com/article",
                snippet="Relevant research information.",
                score=0.9,
            )
        ],
    )

    # Create usable evidence corresponding to that result.
    prepared_evidence = [
        ResearchEvidence(
            source_id="S001",
            title="Example Article",
            url="https://example.com/article",
            content="Relevant research information.",
            evidence_type="snippet",
            extraction_success=False,
        )
    ]

    # Patch the functions used by the research service.
    with (
        patch(
            "app.services.research_service.search_web",
            return_value=search_response,
        ),
        patch(
            "app.services.research_service.prepare_evidence",
            return_value=prepared_evidence,
        ),
        patch(
            "app.services.research_service.generate_for_agent",
            side_effect=[
                "Research findings without citations.",
                "Corrected research findings [S001].",
            ],
        ) as mock_generate,
    ):

        # Execute the complete research service.
        result = research_question(
            query="Example research question",
            llm_api_key="test-provider-key",
            search_api_key="test-search-key",
        )

    # The initial response and one retry should occur.
    assert mock_generate.call_count == 2

    # Verify that the retry was recorded.
    assert result.retries_used == 1

    # The corrected report should pass validation.
    assert result.citation_retry_succeeded is True
    assert result.citation_validation.is_valid is True

    # Confirm the final report contains the valid citation.
    assert "[S001]" in result.report

    # Evaluation should reflect the corrected report.
    assert result.evaluation.citation_validity_rate == 1.0

    # The only available source was cited.
    assert result.evaluation.source_utilization_rate == 1.0


# def test_research_question_no_sources():

#     # Simulate a search that returns no results.
#     empty_response = SearchResponse(
#         query="Unknown topic",
#         results=[]
#     )

#     # Mock search and generation.
#     with patch(
#         "app.services.research_service.search_web",
#         return_value=empty_response
#     ):
#         with patch(
#             "app.services.research_service.generate_for_agent"
#         ) as mock_llm:

#             # Verify that missing evidence raises an error.
#             try:
#                 research_question(
#                     query="Unknown topic",
#                     llm_api_key="dummy-groq-key",
#                     search_api_key="dummy-tavily-key"
#                 )

#             except ValueError as error:
#                 assert "No search results" in str(error)

#             else:
#                 raise AssertionError(
#                     "Expected ValueError for empty search results."
#                 )

#             # No LLM call should occur without evidence.
#             mock_llm.assert_not_called()

# Test the case where both LLM attempts fail citation validation.
def test_research_marks_exhausted_citation_retry():

    # Create a search response containing one source.
    search_response = SearchResponse(
        query="Example research question",
        results=[
            SearchResult(
                source_id="S001",
                title="Example Article",
                url="https://example.com/article",
                snippet="Relevant research information.",
                score=0.9,
            )
        ],
    )

    # Create usable evidence for that source.
    prepared_evidence = [
        ResearchEvidence(
            source_id="S001",
            title="Example Article",
            url="https://example.com/article",
            content="Relevant research information.",
            evidence_type="snippet",
            extraction_success=False,
        )
    ]

    # Mock search, evidence preparation, and LLM generation.
    with (
        patch(
            "app.services.research_service.search_web",
            return_value=search_response,
        ),
        patch(
            "app.services.research_service.prepare_evidence",
            return_value=prepared_evidence,
        ),
        patch(
            "app.services.research_service.generate_for_agent",
            side_effect=[
                "Uncited research report.",
                "Still no citations after retry.",
            ],
        ) as mock_generate,
    ):

        # Run the complete research pipeline.
        result = research_question(
            query="Example research question",
            llm_api_key="test-provider-key",
            search_api_key="test-search-key",
        )

    # Initial generation plus one retry.
    assert mock_generate.call_count == 2

    # Verify the retry limit was reached.
    assert result.retries_used == 1

    # Verify the report is explicitly marked as invalid.
    assert result.status == "citation_validation_failed"

    # Verify final citation validation failed.
    assert result.citation_retry_succeeded is False
    assert result.citation_validation.is_valid is False

    # Verify citation validity is zero.
    assert result.evaluation.citation_validity_rate == 0.0
