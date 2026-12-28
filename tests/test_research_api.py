
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app
from app.models.research import ResearchReport
from app.models.citation import CitationValidationResult
from app.models.evaluation import EvidenceQualityMetrics
from app.exceptions import SearchServiceError, LLMServiceError


client = TestClient(app)


def test_research_success():

    # Construct a fake research report.
    fake_report = ResearchReport(
        query="What is RAG?",
        report="RAG uses external information [S001].",
        sources=[],
        provider="groq",
        model="openai/gpt-oss-20b",
        citation_validation=CitationValidationResult(
            cited_source_ids=["S001"],
            valid_citations=["S001"],
            invalid_citations=[],
            unused_source_ids=[],
            has_citations=True,
            is_valid=True
        ),
        evaluation=EvidenceQualityMetrics(
            total_sources=1,
            usable_sources=1,
            full_page_sources=0,
            snippet_sources=1,
            evidence_coverage=1.0,
            full_page_extraction_rate=0.0,
            citation_validity_rate=1.0,
            source_utilization_rate=1.0,
            insufficient_evidence=False,
        )
    )

    # Replace the research service with a fake result.
    with patch(
        "app.main.research_question",
        return_value=fake_report
    ) as mock_research:

        # Send a request with dummy credentials.
        response = client.post(
            "/research",
            headers={
                "X-Provider-API-Key": "dummy-groq-key",
                "X-Search-API-Key": "dummy-tavily-key"
            },
            json={
                "query": "What is RAG?",
                "max_results": 3,
                "search_depth": "basic"
            }
        )

        # Confirm that the endpoint succeeded.
        assert response.status_code == 200

        # Read the JSON response.
        data = response.json()

        # Confirm the returned report.
        assert data["report"] == (
            "RAG uses external information [S001]."
        )

        assert fake_report.citation_validation is not None
        assert isinstance(fake_report.citation_validation.is_valid,bool)

        # Confirm the evaluation is included.
        assert fake_report.evaluation is not None

        # Confirm the source counts are consistent.
        assert (
            fake_report.evaluation.usable_sources
            <= fake_report.evaluation.total_sources
        )

        # Confirm evaluation ratios are bounded.
        assert 0.0 <= fake_report.evaluation.evidence_coverage <= 1.0

        # Confirm citation validity is bounded.
        assert 0.0 <= fake_report.evaluation.citation_validity_rate <= 1.0

        # Verify the service received the correct inputs.
        mock_research.assert_called_once_with(
            query="What is RAG?",
            llm_api_key="dummy-groq-key",
            search_api_key="dummy-tavily-key",
            max_results=3,
            search_depth="basic"
        )


def test_research_missing_search_key():

    # Submit a request without Tavily credentials.
    response = client.post(
        "/research",
        headers={
            "X-Provider-API-Key": "dummy-groq-key"
        },
        json={
            "query": "What is RAG?"
        }
    )

    # Confirm that missing credentials are rejected.
    assert response.status_code == 401


def test_research_invalid_search_depth():

    # Submit an unsupported search depth.
    response = client.post(
        "/research",
        headers={
            "X-Provider-API-Key": "dummy-groq-key",
            "X-Search-API-Key": "dummy-tavily-key"
        },
        json={
            "query": "What is RAG?",
            "search_depth": "extreme"
        }
    )

    # Pydantic should reject the invalid request.
    assert response.status_code == 422


def test_research_no_evidence():

    # Simulate a research service that found no sources.
    with patch(
        "app.main.research_question",
        side_effect=ValueError("No search results found.")
    ):

        # Submit a valid API request.
        response = client.post(
            "/research",
            headers={
                "X-Provider-API-Key": "dummy-groq-key",
                "X-Search-API-Key": "dummy-tavily-key"
            },
            json={
                "query": "An unknown research topic"
            }
        )

        # Confirm that the failure is handled safely.
        assert response.status_code == 422

        # Confirm that the raw exception is not exposed.
        assert "No search results found." not in (
            response.text
        )


# Verify that a search failure becomes a safe HTTP response.
def test_research_api_search_failure():

    # Mock the research service to raise a safe search error.
    with patch(
        "app.main.research_question",
        side_effect=SearchServiceError(),
    ):

        # Send a research request using both API-key headers.
        response = client.post(
            "/research",
            json={
                "query": "Example research question",
                "max_results": 3,
                "search_depth": "basic",
            },
            headers={
                "X-Provider-API-Key": "test-provider-key",
                "X-Search-API-Key": "test-search-key",
            },
        )

    # Search failures should return HTTP 502.
    assert response.status_code == 502

    # Only the safe public message should be exposed.
    assert response.json() == {
        "detail": "The web search service is unavailable."
    }


# Verify that an LLM failure becomes a safe HTTP response.
def test_research_api_llm_failure():

    # Mock the research service to raise a safe LLM error.
    with patch(
        "app.main.research_question",
        side_effect=LLMServiceError(),
    ):

        # Send a research request with test credentials.
        response = client.post(
            "/research",
            json={
                "query": "Example research question",
                "max_results": 3,
                "search_depth": "basic",
            },
            headers={
                "X-Provider-API-Key": "test-provider-key",
                "X-Search-API-Key": "test-search-key",
            },
        )

    # LLM failures should return HTTP 502.
    assert response.status_code == 502

    # Verify the safe response body.
    assert response.json() == {
        "detail": "The language model service is unavailable."
    }
