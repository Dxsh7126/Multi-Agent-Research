import httpx
from app.models.search import SearchResult, SearchResponse

TAVILY_SEARCH_URL="https://api.tavily.com/search"

def search_web(query: str, api_key: str, max_results: int=5, search_depth: str="basic")->SearchResponse:
    """
    Search the web using Tavily.
    
    Args:
        query: The user's search question.
        api_key: The Tavily API Key.
        max_results: Maximum number of results.
        
    Returns:
        A normalized SearchResponse object.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not api_key or not api_key.strip():
        raise ValueError("Tavily API key is required.")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    if search_depth not in ("basic","advanced"):
        raise ValueError("search_depth must be basic or advanced.")

    #Request payload
    payload = {
        "query":query,
        "search_depth":search_depth,
        "max_results":max_results,
        "include_answer":False,
        "include_raw_content":False,
    }

    #Sends a post request to tavily, includes Authorization header field
    response = httpx.post(
        TAVILY_SEARCH_URL,
        headers={
            "Authorization":f"Bearer {api_key}"
        },
        json=payload,
        timeout=20.0
    )

    #Raise an exception for unsuccessful HTTP status codes
    response.raise_for_status()

    data = response.json()

    results=[]

    #Enumerate gives each result a number so source IDs are generated
    for index,item in enumerate(data.get("results",[]),start=1):

        raw_score = item.get("score")
        result = SearchResult(
            source_id=f"S{index:03d}",
            title=item.get("title",""),
            url=item.get("url",""),
            snippet=item.get("content",""),
            score=(float(raw_score) if raw_score is not None else None)
        )

        results.append(result)

    return SearchResponse(query=query,results=results)