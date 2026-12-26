from pydantic import BaseModel, Field, HttpUrl

class EvidenceDocument(BaseModel):

    source_id: str
    title: str
    url: HttpUrl
    content: str = ""
    #Some websites block automated access. Hence track extraction failure
    extraction_success: bool = False
    error: str | None = None
    character_count: int = Field(default=0,ge=0)

class ResearchEvidence(BaseModel):

    source_id: str
    title: str
    url: HttpUrl
    content: str
    evidence_type: str
    #Some websites block automated access. Hence track extraction failure
    extraction_success: bool
    extraction_error: str | None = None