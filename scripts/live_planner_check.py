import os
from app.graphs.research_graph import research_graph

def main():

    llm_api_key = os.getenv("GROQ_API_KEY")
    search_api_key = os.getenv("TAVILY_API_KEY")

    if not llm_api_key:
        raise RuntimeError("GROQ_API_KEY environment variable is missing.")

    if not search_api_key:
        raise RuntimeError("TAVILY_API_KEY environment variable is missing.")

    initial_state = {
        "query":"Compare RAG and fine-tuning for enterprise AI applications",
        "normalized_query": "",
        "plan": [],
        "status": "pending",
        "error": None,
        "evidence":[]
    }

    result = research_graph.invoke(
        initial_state,
        config={
            "configurable":{
                "llm_api_key":llm_api_key,
                "search_api_key":search_api_key
            }
        },
    )

    print("\nStatus:", result["status"])
    print("Normalized query:", result["normalized_query"])

    print("\nResearch Plan:")

    for index, task in enumerate(result["plan"], start=1):
        print(f"{index}. {task}")

    print("\nCollected Evidence:")

    for item in result["evidence"]:
        print(f"\nSource ID: {item.source_id}")
        print(f"Title: {item.title}")
        print(f"URL: {item.url}")
        print(f"Content: {item.content[:300]}")

    print("\nTotal evidence:", len(result["evidence"]))

    if result["error"]:
        print("\nError:", result["error"])

    # Verify credentials are not exposed
    assert "llm_api_key" not in result
    assert "search_api_key" not in result
    assert llm_api_key not in str(result)
    assert search_api_key not in str(result)

    # Verify complete workflow
    assert result["status"] == "research_completed"
    assert 2 <= len(result["plan"]) <= 6
    assert len(result["evidence"]) > 0

    print("\nLive Planner + Researcher integration test passed!")

# Run the live integration test only when executed directly.
if __name__ == "__main__":
    main()