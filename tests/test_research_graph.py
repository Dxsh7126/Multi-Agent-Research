
from unittest.mock import patch

from app.graphs.research_graph import research_graph

from app.models.planner import ResearchPlan

from app.agents.planner import PlannerOutputError
from app.models.researcher import MultiTaskResearchResult
from app.models.researcher import ProvernanceEvidence
import pytest

# Helper function to create consistent initial graph state.
def make_initial_state(query: str) -> dict:

    # Return the initial fields required by ResearchState.
    return {
        "query": query,
        "normalized_query": "",
        "plan": [],
        "status": "pending",
        "error": None,
        "evidence":[]
    }


# Verify that the graph generates a plan using the Planner Agent.
def test_graph_generates_llm_plan():

    # Create a valid structured plan.
    mock_plan = ResearchPlan(
        tasks=[
            "Explain the fundamentals of vector databases",
            "Compare vector databases with traditional databases",
        ]
    )

    # Mock the Planner Agent function.
    with patch(
        "app.graphs.research_graph.generate_research_plan",
        return_value=mock_plan,
    ) as mock_planner:

        # Invoke the graph with a runtime API key.
        result = research_graph.invoke(
            make_initial_state("  Explain vector databases  "),
            config={
                "configurable": {
                    "llm_api_key": "test-key",
                }
            },
        )

    # Verify that the graph reports successful planning.
    assert result["status"] == "research_failed"

    # Verify that the validated tasks are stored in state.
    assert result["plan"] == mock_plan.tasks

    # Verify that the normalized question was passed to the Planner.
    mock_planner.assert_called_once_with(
        query="Explain vector databases",
        api_key="test-key",
    )

    # Ensure the API key is not returned as graph state.
    assert "llm_api_key" not in result


# Verify that empty questions are rejected before calling the LLM.
def test_graph_rejects_empty_question():

    # Mock the Planner Agent to detect unwanted calls.
    with patch(
        "app.graphs.research_graph.generate_research_plan"
    ) as mock_planner:

        # Invoke the graph with whitespace only.
        result = research_graph.invoke(
            make_initial_state("   "),
        )

    # Verify rejection status.
    assert result["status"] == "rejected"

    # Verify no plan was generated.
    assert result["plan"] == []

    # Verify the Planner Agent was not called.
    mock_planner.assert_not_called()


# Verify that missing credentials cause a safe planning failure.
def test_graph_rejects_missing_api_key():

    # Mock the Planner Agent to detect unwanted calls.
    with patch(
        "app.graphs.research_graph.generate_research_plan"
    ) as mock_planner:

        # Invoke the graph without runtime credentials.
        result = research_graph.invoke(
            make_initial_state("Explain AI agents"),
        )

    # Verify the expected failure status.
    assert result["status"] == "planning_failed"

    # Verify a safe error message is returned.
    assert result["error"] == (
        "An LLM API key is required for planning."
    )

    # Verify the model was never called.
    mock_planner.assert_not_called()


# Verify that invalid Planner output is handled gracefully.
def test_graph_handles_invalid_planner_output():

    # Mock the Planner Agent to raise a structured-output error.
    with patch(
        "app.graphs.research_graph.generate_research_plan",
        side_effect=PlannerOutputError("Invalid JSON"),
    ):

        # Invoke the graph with valid runtime credentials.
        result = research_graph.invoke(
            make_initial_state("Explain AI agents"),
            config={
                "configurable": {
                    "llm_api_key": "test-key",
                }
            },
        )

    # Verify a safe failure status.
    assert result["status"] == "planning_failed"

    # Verify the plan is empty.
    assert result["plan"] == []

    # Verify a safe error message.
    assert result["error"] == (
        "The research planner could not generate a valid plan."
    )


# Verify that the Researcher executes after successful planning.
def test_graph_executes_researcher():

    # Create a valid Planner output.
    plan = ResearchPlan(
        tasks=[
            "Explain retrieval augmented generation",
            "Compare retrieval augmented generation with fine tuning",
        ]
    )

    # Create simulated research evidence.
    evidence = ProvernanceEvidence(
        source_id="S001",
        title="RAG Overview",
        url="https://example.com/rag",
        content="RAG retrieves relevant external information.",
        evidence_type="snippet",
        extraction_success=False,
        discovered_by_tasks=[plan.tasks[0]],
    )

    # Mock the aggregated Researcher result.
    research_result = MultiTaskResearchResult(
        evidence=[evidence],
        usable_evidence_count=1,
        succeeded=True,
    )

    # Mock both agent functions.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            return_value=plan,
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
            return_value=research_result,
        ) as mock_researcher,
    ):

        # Execute the complete graph.
        result = research_graph.invoke(
            make_initial_state("Explain RAG"),
            config={
                "configurable": {
                    "llm_api_key": "test-llm-key",
                    "search_api_key": "test-search-key",
                }
            },
        )

    # Verify research completed.
    assert result["status"] == "research_completed"

    # Verify evidence is available in shared state.
    assert len(result["evidence"]) == 1

    # Verify the Researcher received the Planner's tasks.
    mock_researcher.assert_called_once_with(
        tasks=plan.tasks,
        search_api_key="test-search-key",
    )

    # Verify credentials were not stored in graph state.
    assert "llm_api_key" not in result
    assert "search_api_key" not in result


# Verify that missing search credentials prevent research.
def test_graph_handles_missing_search_key():

    # Create a valid research plan.
    plan = ResearchPlan(
        tasks=[
            "Explain AI agent architectures",
            "Compare AI agents with traditional automation",
        ]
    )

    # Mock Planner and Researcher.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            return_value=plan,
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
        ) as mock_researcher,
    ):

        # Provide only the LLM API key.
        result = research_graph.invoke(
            make_initial_state("Explain AI agents"),
            config={
                "configurable": {
                    "llm_api_key": "test-llm-key",
                }
            },
        )

    # Verify research failure.
    assert result["status"] == "research_failed"

    # Verify no research requests were made.
    mock_researcher.assert_not_called()


# Verify that Planner failures do not trigger research.
def test_graph_skips_research_after_planning_failure():

    # Mock the Planner to return invalid output.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            side_effect=PlannerOutputError("Invalid plan"),
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
        ) as mock_researcher,
    ):

        # Execute the graph with both credentials.
        result = research_graph.invoke(
            make_initial_state("Explain AI agents"),
            config={
                "configurable": {
                    "llm_api_key": "test-llm-key",
                    "search_api_key": "test-search-key",
                }
            },
        )

    # Verify planning failure was preserved.
    assert result["status"] == "planning_failed"

    # Verify the Researcher was skipped.
    mock_researcher.assert_not_called()


# Verify that empty evidence produces a controlled failure.
def test_graph_handles_empty_research_evidence():

    # Create a valid plan.
    plan = ResearchPlan(
        tasks=[
            "Explain vector databases",
            "Compare vector databases with relational databases",
        ]
    )

    # Simulate research that returned no usable evidence.
    research_result = MultiTaskResearchResult(
        evidence=[],
        usable_evidence_count=0,
        succeeded=False,
    )

    # Mock both agents.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            return_value=plan,
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
            return_value=research_result,
        ),
    ):

        # Execute the graph.
        result = research_graph.invoke(
            make_initial_state("Explain vector databases"),
            config={
                "configurable": {
                    "llm_api_key": "test-llm-key",
                    "search_api_key": "test-search-key",
                }
            },
        )

    # Verify research failed safely.
    assert result["status"] == "research_failed"

    # Verify evidence remains empty.
    assert result["evidence"] == []

    # Verify a meaningful error is available.
    assert result["error"] == "No usable research evidence was found."



# Import the safe search exception.
from app.exceptions import SearchServiceError


# Verify that a search outage produces a controlled graph failure.
def test_graph_handles_search_service_failure():

    # Create a valid plan.
    plan = ResearchPlan(
        tasks=[
            "Explain enterprise RAG architecture",
            "Compare RAG with fine tuning",
        ]
    )

    # Mock the Planner and Researcher.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            return_value=plan,
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
            side_effect=SearchServiceError(),
        ),
    ):

        # Execute the graph.
        result = research_graph.invoke(
            make_initial_state("Explain enterprise RAG"),
            config={
                "configurable": {
                    "llm_api_key": "test-llm-key",
                    "search_api_key": "test-search-key",
                }
            },
        )

    # The graph should fail safely.
    assert result["status"] == "research_failed"

    # No evidence should be returned.
    assert result["evidence"] == []

    # Internal provider details should not be exposed.
    assert result["error"] == (
        "The research service could not collect evidence."
    )


# Verify that unexpected programming errors propagate.
def test_graph_does_not_hide_programming_errors():

    # Create a valid plan.
    plan = ResearchPlan(
        tasks=[
            "Explain enterprise RAG architecture",
            "Compare RAG with fine tuning",
        ]
    )

    # Mock the Planner and Researcher.
    with (
        patch(
            "app.graphs.research_graph.generate_research_plan",
            return_value=plan,
        ),
        patch(
            "app.graphs.research_graph.execute_research_plan",
            side_effect=TypeError("Unexpected programming error"),
        ),
    ):

        # Unexpected errors should not be silently swallowed.
        with pytest.raises(TypeError):
            research_graph.invoke(
                make_initial_state("Explain enterprise RAG"),
                config={
                    "configurable": {
                        "llm_api_key": "test-llm-key",
                        "search_api_key": "test-search-key",
                    }
                },
            )
