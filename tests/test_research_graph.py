from app.graphs.research_graph import research_graph

#Verify that the graph prerpares the question and creates a plan
def test_research_graph_creates_plan():

    initial_state = {
        "query": "   What is Retrieval-Augmented Generation?  ",
        "normalized_query":"",
        "plan":[],
        "status":"pending",
        "error":None
    }

    result = research_graph.invoke(initial_state)

    assert result["normalized_query"] == ("What is Retrieval-Augmented Generation?")

    assert len(result["plan"]) == 3

    assert all("What is Retrieval-Augmented Generation?" in task for task in result["plan"])

#Verify that graph nodes run in the correct order
def test_research_graph_uses_normalized_query():

    initial_state = {
        "query":" Explain vector databases  ",
        "normalized_query":"",
        "plan": [],
        "status":"pending",
        "error":None
    }

    result = research_graph.invoke(initial_state)

    assert result["plan"][0] == ("Identify the main concepts in: Explain vector databases")

def test_research_graph_routes_valid_question():

    initial_state = {
        "query":"Explain AI agents",
        "normalized_query":"",
        "plan":[],
        "status":"pending",
        "error":None
    }

    result = research_graph.invoke(initial_state)
    assert result["status"] == "planned"

    assert result["error"] is None

    assert len(result["plan"]) == 3


def test_research_graph_rejects_empty_questions():

    initial_state = {
        "query": "   ",
        "normalized_query": "",
        "plan": [],
        "status": "pending",
        "error": None,
    }

    result = research_graph.invoke(initial_state)

    assert result["status"] == "rejected"

    assert result["plan"] == []

    assert result["error"] == ("Research question cannot be empty.")
