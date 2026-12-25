import os
from dotenv import load_dotenv
from app.tools.web_search import search_web

load_dotenv()

api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("TAVILY_API_KEY is missing.")

response = search_web(
    query="What is RAG?",
    api_key=api_key,
    max_results=3
)

print(f"Search Query: {response.query}")

for result in response.results:
    print(f"Source: {result.source_id}")
    print(f"Title: {result.title}")
    print(f"URL: {result.url}")
    print(f"Snippet: {result.snippet[:250]}")
    print("-"*50)