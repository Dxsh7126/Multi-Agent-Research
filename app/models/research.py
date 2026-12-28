from pydantic import BaseModel, Field
from app.models.search import SearchResult
from typing import Literal
from app.models.evidence import ResearchEvidence
from app.models.citation import CitationValidationResult
from app.models.evaluation import EvidenceQualityMetrics

class ResearchReport(BaseModel):

    query:str
    report:str
    sources: list[ResearchEvidence] = Field(default_factory=list)
    provider:str
    model:str
    citation_validation: CitationValidationResult
    evaluation: EvidenceQualityMetrics
    retries_used: int = Field(default=0,ge=0)
    citation_retry_succeeded: bool = False
    status: Literal[
        "completed",
        "insufficient_evidence",
        "citation_validation_failed",
    ] = "completed"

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