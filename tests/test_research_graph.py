
from unittest.mock import patch

from app.graphs.research_graph import research_graph

from app.models.planner import ResearchPlan

from app.agents.planner import PlannerOutputError


# Helper function to create consistent initial graph state.
def make_initial_state(query: str) -> dict:

    # Return the initial fields required by ResearchState.
    return {
        "query": query,
        "normalized_query": "",
        "plan": [],
        "status": "pending",
        "error": None,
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
    assert result["status"] == "planned"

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
