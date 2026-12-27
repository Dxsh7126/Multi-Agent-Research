from pydantic import BaseModel, Field

class EvidenceQualityMetrics(BaseModel):

    total_sources: int = Field(ge=0)

    usable_sources: int = Field(ge=0)

    full_page_sources: int = Field(ge=0)

    snippet_sources: int = Field(ge=0)

    evidence_coverage: float = Field(ge=0.0, le=1.0)

    #Fraction of retrieved sources with full-page content.
    full_page_extraction_rate: float = Field(ge=0.0, le=1.0)

    #Fraction of recognized citation IDs that are valid.
    citation_validity_rate: float = Field(ge=0.0, le=1.0)

    #Fraction of usable evidence sources cited in the report.
    source_utilization_rate: float = Field(ge=0.0, le=1.0)

    #Flag reports with no usable evidence.
    insufficient_evidence: bool