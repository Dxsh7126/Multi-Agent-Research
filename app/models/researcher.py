from pydantic import BaseModel,Field
from app.models.evidence import ResearchEvidence

#ResearchEvidence describes individual sources while this describes the outcome of an entire research task
class ResearchTaskResult(BaseModel):

    task:str
    evidence: list[ResearchEvidence] = Field(default_factory=list)
    usable_evidence_count: int = Field(default=0,ge=0)

    succeeded: bool =False

class ProvernanceEvidence(BaseModel):

    source_id:str
    title:str
    url:str
    content:str
    evidence_type:str
    extraction_success: bool

    discovered_by_tasks: list[str] = Field(default_factory=list)


class MultiTaskResearchResult(BaseModel):

    task_results: list[ResearchTaskResult] = Field(default_factory=list)

    evidence: list[ProvernanceEvidence] = Field(default_factory=list)

    usable_evidence_count: int = Field(default=0,ge=0)

    succeeded: bool = False