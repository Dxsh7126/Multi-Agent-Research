from langgraph.graph import StateGraph, START, END
from app.graphs.state import ResearchState
from typing import Literal

def prepare_question(state: ResearchState) -> dict:

    original_query = state["query"]

    normalized_query = original_query.strip()

    return {"normalized_query":normalized_query}

def route_question(state: ResearchState) -> Literal["create_plan","reject_question"]:

    if state["normalized_query"]:
        return "create_plan"

    return "reject_question"

def create_plan(state: ResearchState) -> dict:

    query = state["normalized_query"]

    #Simple deterministic plan for now
    plan = [
        f"Identify the main concepts in: {query}",
        f"Find reliable sources about: {query}",
        f"Summarize the evidence for: {query}"
    ]

    return {"plan":plan, "status":"planned","error":None}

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