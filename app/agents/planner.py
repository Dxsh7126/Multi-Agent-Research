import json
from pydantic import ValidationError
from app.models.planner import ResearchPlan
from app.services.llm_service import generate_for_agent
from app.exceptions import LLMServiceError

#Model returned a response, but that response couldn't be accepted as a valid research plan.
class PlannerOutputError(Exception):
    """Indicates that the planner returned invalid structured output."""


def build_planner_propmt(query: str) -> str:

    return f"""
You are a research planning agent.

Your job is to break a research question into focused research tasks.

Research question:
{query}

Requirements:
- Return between 2 and 6 research tasks.
- Every task must be specific and independently researchable.
- Avoid redundant tasks.
- Do not answer the research question.
- Return ONLY valid JSON.
- Do not include Markdown code fences or explanations.

Required JSON format:
{{
  "tasks": [
    "First research task",
    "Second research task"
  ]
}}
""".strip()


def generate_research_plan(query: str, api_key: str) -> ResearchPlan:

    prompt = build_planner_propmt(query)

    try:
        raw_response = generate_for_agent(
            "planner",
            prompt,
            api_key
        )

    except Exception as exc:
        raise LLMServiceError() from exc

    try:
        parsed_response = json.loads(raw_response)

        return ResearchPlan.model_validate(parsed_response)

    #Catch malformed JSON and schema-validation failures
    except (json.JSONDecodeError, ValidationError, TypeError) as exc:
        raise PlannerOutputError("The planner returned an invalid research plan.") from exc