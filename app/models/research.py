from pydantic import BaseModel, Field
from app.models.search import SearchResult
from typing import Literal

class ResearchReport(BaseModel):

    query:str
    report:str
    sources: list[SearchResult] = Field(default_factory=list)
    provider:str
    model:str

#Define the request body for the research endpoint
class ResearchRequest(BaseModel):

    query: str = Field(
        min_length=1,
        max_length=10000
    )

    max_results: int = Field(
        default = 5,
        ge=1,
        le=10
    )

    #Restrict depth to supported values
    search_depth: Literal["basic","advanced"] = "basic"