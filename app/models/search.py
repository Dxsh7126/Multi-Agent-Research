from pydantic import BaseModel, Field

class SearchResult(BaseModel):

    #Own indentifier for tracking this source.
    source_id: str

    #Title returned by search provider/
    title: str

    #Original URL of the source.
    url: str

    #Search-result excerpt
    snippet: str

    #Relevance Score from the provider
    score: float | None = Field(default=None)


class SearchResponse(BaseModel):

    query: str
    results: list[SearchResult]