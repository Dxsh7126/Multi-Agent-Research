from langgraph.graph import StateGraph, START, END
from app.graphs.state import ResearchState
from typing import Literal
from langchain_core.runnables import RunnableConfig
from app.agents.planner import generate_research_plan, PlannerOutputError
from app.exceptions import LLMServiceError

def prepare_question(state: ResearchState) -> dict:

    original_query = state["query"]

    normalized_query = original_query.strip()

    return {"normalized_query":normalized_query}

#Routing function which accepts or rejects the research question.
def route_question(state: ResearchState) -> Literal["create_plan","reject_question"]:

    #Continue to the planner agent if the question is valid.
    if state["normalized_query"]:
        return "create_plan"

    return "reject_question"

def create_plan(state: ResearchState,config: RunnableConfig) -> dict:

    configurable = config.get("configurable",{})

    api_key = configurable.get("llm_api_key")

    if not api_key:
        return {
            "plan":[],
            "status":"planning_failed",
            "error":"An LLM API key is required for planning."
        }

    try:
        plan = generate_research_plan(
            query=state["normalized_query"],
            api_key=api_key
        )

    #planning_failed for missing creds, invalid structured output or provider errors
    except (PlannerOutputError, LLMServiceError):
        return {
            "plan":[],
            "status":"planning_failed",
            "error":"The research planner could not generate a valid plan."
        }

    return {
        "plan":plan.tasks,
        "status":"planned",
        "error":None
    }

def reject_question(state: ResearchState) -> dict:

    return {
        "plan":[],
        "status":"rejected",
        "error":"Research question cannot be empty."
    }


builder = StateGraph(ResearchState)

builder.add_node("prepare_question",prepare_question)
builder.add_node("create_plan",create_plan)
builder.add_node("reject_question",reject_question)

builder.add_edge(START,"prepare_question")
builder.add_conditional_edges(
    "prepare_question",
    route_question,
    {
        "create_plan":"create_plan",
        "reject_question":"reject_question"
    },
)
builder.add_edge("create_plan",END)
builder.add_edge("reject_question",END)

research_graph = builder.compile()