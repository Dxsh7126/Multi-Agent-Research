import os
from app.graphs.research_graph import research_graph

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY environment variable is missing.")

initial_state = {
    "query":"Compare RAG and fine-tuning for enterprise AI applications",
    "normalized_query": "",
    "plan": [],
    "status": "pending",
    "error": None,
}

result = research_graph.invoke(
    initial_state,
    config={
        "configurable":{
            "llm_api_key":api_key,
        }
    },
)

print("Status:",result["status"])
print("Normalized query:",result["normalized_query"])
print("Plan:")

for index,task in enumerate(result["plan"],start=1):
    print(f"{index}. {task}")


if result["error"]:
    print("Error:",result["error"])

assert "llm_api_key" not in result
assert api_key not in str(result)

assert result["status"] == "planned"
assert 2<=len(result["plan"]) <=6

print("\nLive Planner integration test passed!")

