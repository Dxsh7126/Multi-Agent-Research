
from unittest.mock import patch

import pytest

from app.agents.researcher import execute_research_task

from app.models.search import SearchResponse, SearchResult
from app.models.evidence import ResearchEvidence
from app.agents.researcher import execute_research_plan
from app.models.researcher import ResearchTaskResult

# Verify that the Researcher collects usable evidence.
def test_researcher_collects_evidence():

    # Create a simulated search response.
    search_response = SearchResponse(
        query="Explain retrieval augmented generation",
        results=[
            SearchResult(
                source_id="S001",
                title="RAG Overview",
                url="https://example.com/rag",
                snippet="RAG combines retrieval and generation.",
                score=0.9,
            )
        ],
    )

    # Create simulated extracted evidence.
    evidence = [
        ResearchEvidence(
            source_id="S001",
            title="RAG Overview",
            url="https://example.com/rag",
            content="RAG combines retrieval and generation.",
            evidence_type="snippet",
            extraction_success=False,
        )
    ]

    # Replace search and extraction with predictable mock results.
    with (
        patch(
            "app.agents.researcher.search_web",
            return_value=search_response,
        ) as mock_search,
        patch(
            "app.agents.researcher.prepare_evidence",
            return_value=evidence,
        ),
    ):

        # Execute one research task.
        result = execute_research_task(
            task="Explain retrieval augmented generation",
            search_api_key="test-search-key",
        )

    # Verify the task was preserved.
    assert result.task == "Explain retrieval augmented generation"

    # Verify one usable evidence item was collected.
    assert result.usable_evidence_count == 1

    # Verify successful evidence collection.
    assert result.succeeded is True

    # Verify the source ID was preserved.
    assert result.evidence[0].source_id == "S001"

    # Verify the correct search query was used.
    mock_search.assert_called_once_with(
        query="Explain retrieval augmented generation",
        api_key="test-search-key",
        max_results=5,
        search_depth="basic",
    )


# Verify that empty tasks are rejected.
def test_researcher_rejects_empty_task():

    # Mock the search tool to ensure it is never called.
    with patch(
        "app.agents.researcher.search_web"
    ) as mock_search:

        # Empty tasks should raise a validation error.
        with pytest.raises(ValueError):
            execute_research_task(
                task="   ",
                search_api_key="test-search-key",
            )

    # No external request should have occurred.
    mock_search.assert_not_called()


# Verify that the Researcher handles empty search results.
def test_researcher_handles_no_results():

    # Simulate a search response with no sources.
    search_response = SearchResponse(
        query="Unanswerable research task",
        results=[],
    )

    # Mock the search and evidence services.
    with (
        patch(
            "app.agents.researcher.search_web",
            return_value=search_response,
        ),
        patch(
            "app.agents.researcher.prepare_evidence",
            return_value=[],
        ),
    ):

        # Execute a task without available sources.
        result = execute_research_task(
            task="Unanswerable research task",
            search_api_key="test-search-key",
        )

    # No usable evidence should be found.
    assert result.usable_evidence_count == 0

    # The task should be marked unsuccessful.
    assert result.succeeded is False

    # The evidence list should remain empty.
    assert result.evidence == []

# Verify that duplicate sources are merged across tasks.
def test_research_plan_deduplicates_sources():

    # Create evidence from the first task.
    first_evidence = ResearchEvidence(
        source_id="S001",
        title="RAG Overview",
        url="https://example.com/rag?utm_source=test",
        content="RAG retrieves external documents.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Create the same source with a different tracking URL.
    second_evidence = ResearchEvidence(
        source_id="S001",
        title="RAG Overview",
        url="https://example.com/rag",
        content="RAG retrieves external documents.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Create a unique source from the second task.
    third_evidence = ResearchEvidence(
        source_id="S002",
        title="Fine-Tuning Overview",
        url="https://example.com/fine-tuning",
        content="Fine-tuning updates model parameters.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Mock two single-task results.
    task_results = [
        ResearchTaskResult(
            task="Explain retrieval augmented generation",
            evidence=[first_evidence],
            usable_evidence_count=1,
            succeeded=True,
        ),
        ResearchTaskResult(
            task="Compare RAG with fine tuning",
            evidence=[second_evidence, third_evidence],
            usable_evidence_count=2,
            succeeded=True,
        ),
    ]

    # Replace single-task execution with predictable results.
    with patch(
        "app.agents.researcher.execute_research_task",
        side_effect=task_results,
    ):

        # Execute both Planner tasks.
        result = execute_research_plan(
            tasks=[
                "Explain retrieval augmented generation",
                "Compare RAG with fine tuning",
            ],
            search_api_key="test-search-key",
        )

    # Three retrieved entries should become two unique sources.
    assert len(result.evidence) == 2

    # Verify global source IDs.
    assert [item.source_id for item in result.evidence] == [
        "S001",
        "S002",
    ]

    # Verify the shared source records both discovery tasks.
    assert result.evidence[0].discovered_by_tasks == [
        "Explain retrieval augmented generation",
        "Compare RAG with fine tuning",
    ]

    # Verify that two usable unique sources were collected.
    assert result.usable_evidence_count == 2


# Verify that no tasks produce an empty aggregated result.
def test_research_plan_handles_empty_tasks():

    # Ensure the single-task Researcher is never called.
    with patch(
        "app.agents.researcher.execute_research_task"
    ) as mock_execute:

        # Execute an empty plan.
        result = execute_research_plan(
            tasks=[],
            search_api_key="test-search-key",
        )

    # No task execution should occur.
    mock_execute.assert_not_called()

    # No evidence should be returned.
    assert result.evidence == []

    # The overall result should be unsuccessful.
    assert result.succeeded is False


# Verify that distinct URLs receive distinct global IDs.
def test_research_plan_assigns_unique_source_ids():

    # Create two sources with the same task-level ID.
    first = ResearchEvidence(
        source_id="S001",
        title="First Article",
        url="https://example.com/first",
        content="First source content.",
        evidence_type="snippet",
        extraction_success=False,
    )

    second = ResearchEvidence(
        source_id="S001",
        title="Second Article",
        url="https://example.com/second",
        content="Second source content.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Mock two research task results.
    task_results = [
        ResearchTaskResult(
            task="Research topic one",
            evidence=[first],
            usable_evidence_count=1,
            succeeded=True,
        ),
        ResearchTaskResult(
            task="Research topic two",
            evidence=[second],
            usable_evidence_count=1,
            succeeded=True,
        ),
    ]

    # Mock single-task execution.
    with patch(
        "app.agents.researcher.execute_research_task",
        side_effect=task_results,
    ):

        # Aggregate both tasks.
        result = execute_research_plan(
            tasks=["Research topic one", "Research topic two"],
            search_api_key="test-search-key",
        )

    # Verify globally unique IDs.
    assert [item.source_id for item in result.evidence] == [
        "S001",
        "S002",
    ]


# Verify that full-page evidence replaces a duplicate snippet.
def test_research_plan_prefers_full_page_evidence():

    # First task discovers only a short snippet.
    snippet = ResearchEvidence(
        source_id="S001",
        title="RAG Article",
        url="https://example.com/rag",
        content="Short snippet.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Second task successfully extracts the full article.
    full_page = ResearchEvidence(
        source_id="S001",
        title="RAG Article",
        url="https://example.com/rag?utm_source=search",
        content="Detailed full-page explanation of RAG architecture.",
        evidence_type="full_page",
        extraction_success=True,
    )

    # Simulate results from two Planner tasks.
    results = [
        ResearchTaskResult(
            task="Explain RAG",
            evidence=[snippet],
            usable_evidence_count=1,
            succeeded=True,
        ),
        ResearchTaskResult(
            task="Study RAG architecture",
            evidence=[full_page],
            usable_evidence_count=1,
            succeeded=True,
        ),
    ]

    # Mock the single-task Researcher.
    with patch(
        "app.agents.researcher.execute_research_task",
        side_effect=results,
    ):
        result = execute_research_plan(
            tasks=["Explain RAG", "Study RAG architecture"],
            search_api_key="test-key",
        )

    # Only one unique source should remain.
    assert len(result.evidence) == 1

    # The better full-page content should be preserved.
    assert result.evidence[0].content == full_page.content
    assert result.evidence[0].extraction_success is True

    # Both discovery tasks must remain recorded.
    assert result.evidence[0].discovered_by_tasks == [
        "Explain RAG",
        "Study RAG architecture",
    ]

    # Global citation IDs must remain stable.
    assert result.evidence[0].source_id == "S001"


# Verify that a later lower-quality snippet cannot replace full-page evidence.
def test_research_plan_does_not_downgrade_evidence():

    # First task obtains successfully extracted content.
    full_page = ResearchEvidence(
        source_id="S001",
        title="AI Research",
        url="https://example.com/ai",
        content="Detailed full-page evidence about AI systems.",
        evidence_type="full_page",
        extraction_success=True,
    )

    # Second task finds the same URL but extracts only a snippet.
    snippet = ResearchEvidence(
        source_id="S001",
        title="AI Research",
        url="https://example.com/ai",
        content="Brief snippet.",
        evidence_type="snippet",
        extraction_success=False,
    )

    # Simulate both task results.
    results = [
        ResearchTaskResult(
            task="Research AI systems",
            evidence=[full_page],
            usable_evidence_count=1,
            succeeded=True,
        ),
        ResearchTaskResult(
            task="Compare AI systems",
            evidence=[snippet],
            usable_evidence_count=1,
            succeeded=True,
        ),
    ]

    # Execute aggregation with mocked task results.
    with patch(
        "app.agents.researcher.execute_research_task",
        side_effect=results,
    ):
        result = execute_research_plan(
            tasks=["Research AI systems", "Compare AI systems"],
            search_api_key="test-key",
        )

    # The full-page evidence should remain unchanged.
    assert len(result.evidence) == 1
    assert result.evidence[0].content == full_page.content
    assert result.evidence[0].evidence_type == "full_page"

    # Provenance should include both tasks.
    assert len(result.evidence[0].discovered_by_tasks) == 2



# Import HTTPX to simulate network errors.
import httpx

# Import our sanitized search exception.
from app.exceptions import SearchServiceError


# Verify that HTTP failures are converted to safe search errors.
def test_researcher_sanitizes_http_failure():

    # Mock Tavily search to simulate a network failure.
    with patch(
        "app.agents.researcher.search_web",
        side_effect=httpx.ConnectError(
            "Connection failed: sensitive internal details"
        ),
    ):

        # The Researcher should raise a sanitized exception.
        with pytest.raises(SearchServiceError) as error:
            execute_research_task(
                task="Research enterprise RAG systems",
                search_api_key="test-key",
            )

    # The public exception message must not expose internal details.
    assert "sensitive internal details" not in str(error.value)


# Verify that programming errors are not disguised as search failures.
def test_researcher_preserves_programming_errors():

    # Simulate a programming mistake inside the search integration.
    with patch(
        "app.agents.researcher.search_web",
        side_effect=TypeError("Incorrect function arguments"),
    ):

        # Unexpected TypeError should propagate for debugging.
        with pytest.raises(TypeError):
            execute_research_task(
                task="Research enterprise RAG systems",
                search_api_key="test-key",
            )
