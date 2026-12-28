
from unittest.mock import patch

import pytest
from app.exceptions import SearchServiceError, LLMServiceError
from app.services.research_service import research_question
from app.models.search import SearchResult, SearchResponse
from app.models.evidence import ResearchEvidence


def test_search_failure_is_sanitized():

    # Simulate a sensitive provider exception.
    sensitive_error = RuntimeError(
        "Provider failed with secret-key-123"
    )

    # Replace the search provider with a failing mock.
    with patch(
        "app.services.research_service.search_web",
        side_effect=sensitive_error,
    ):

        # The research service should raise a safe error.
        with pytest.raises(SearchServiceError) as error:
            research_question(
                query="Example question",
                llm_api_key="test-provider-key",
                search_api_key="test-search-key",
            )

    # The public error must not expose the secret.
    assert "secret-key-123" not in str(error.value)

    # Verify the safe public message.
    assert str(error.value) == (
        "The web search service is unavailable."
    )


def test_llm_failure_is_sanitized():

    # Create one simulated search result.
    search_response = SearchResponse(
        query="Example question",
        results=[
            SearchResult(
                source_id="S001",
                title="Example",
                url="https://example.com",
                snippet="Relevant evidence.",
                score=0.9,
            )
        ],
    )

    # Create usable evidence so generation is attempted.
    evidence = [
        ResearchEvidence(
            source_id="S001",
            title="Example",
            url="https://example.com",
            content="Relevant evidence.",
            evidence_type="snippet",
            extraction_success=False,
        )
    ]

    # Mock the search, extraction, and LLM functions.
    with (
        patch(
            "app.services.research_service.search_web",
            return_value=search_response,
        ),
        patch(
            "app.services.research_service.prepare_evidence",
            return_value=evidence,
        ),
        patch(
            "app.services.research_service.generate_for_agent",
            side_effect=RuntimeError(
                "Groq failure with secret-key-456"
            ),
        ),
    ):

        # The research service should raise a safe error.
        with pytest.raises(LLMServiceError) as error:
            research_question(
                query="Example question",
                llm_api_key="test-provider-key",
                search_api_key="test-search-key",
            )

    # Verify the secret does not appear publicly.
    assert "secret-key-456" not in str(error.value)

    # Verify the safe error message.
    assert str(error.value) == (
        "The language model service is unavailable."
    )
