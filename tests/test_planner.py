
from unittest.mock import patch

import pytest

from app.agents.planner import generate_research_plan, PlannerOutputError

# Import the safe provider error.
from app.exceptions import LLMServiceError


# Verify that a valid JSON plan is accepted.
def test_planner_accepts_valid_plan():

    # Simulate a valid model response.
    response = """
    {
      "tasks": [
        "Explain how retrieval augmented generation works",
        "Compare retrieval augmented generation with fine tuning"
      ]
    }
    """

    # Mock the LLM so no real API request occurs.
    with patch(
        "app.agents.planner.generate_for_agent",
        return_value=response,
    ):
        # Generate and validate the research plan.
        result = generate_research_plan(
            query="Compare RAG and fine-tuning",
            api_key="test-key",
        )

    # Verify the expected number of tasks.
    assert len(result.tasks) == 2

    # Verify the first task.
    assert result.tasks[0] == (
        "Explain how retrieval augmented generation works"
    )


# Verify that malformed JSON is rejected.
def test_planner_rejects_malformed_json():

    # Mock a response that is not valid JSON.
    with patch(
        "app.agents.planner.generate_for_agent",
        return_value="This is not JSON",
    ):

        # Expect a structured-output error.
        with pytest.raises(PlannerOutputError):
            generate_research_plan(
                query="Explain AI agents",
                api_key="test-key",
            )


# Verify that empty tasks are rejected.
def test_planner_rejects_empty_tasks():

    # Simulate a response containing an empty task.
    response = """
    {
      "tasks": [
        "Explain the fundamentals of AI agents",
        "   "
      ]
    }
    """

    # Mock the LLM response.
    with patch(
        "app.agents.planner.generate_for_agent",
        return_value=response,
    ):

        # Expect validation to fail.
        with pytest.raises(PlannerOutputError):
            generate_research_plan(
                query="Explain AI agents",
                api_key="test-key",
            )


# Verify that provider errors are sanitized.
def test_planner_sanitizes_provider_errors():

    # Simulate a provider failure containing sensitive information.
    with patch(
        "app.agents.planner.generate_for_agent",
        side_effect=RuntimeError("secret-api-key-123"),
    ):

        # Verify that a safe provider exception is raised.
        with pytest.raises(LLMServiceError) as error:
            generate_research_plan(
                query="Explain AI agents",
                api_key="test-key",
            )

    # Ensure sensitive information is not in the public message.
    assert "secret-api-key-123" not in str(error.value)
