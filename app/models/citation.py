from pydantic import BaseModel, Field

class CitationValidationResult(BaseModel):

    #All source IDs found in the generated report
    cited_source_ids: list[str] = Field(default_factory=list)

    valid_citations: list[str] = Field(default_factory=list)

    #Citations that reference nonexistent evidence
    invalid_citations: list[str] = Field(default_factory=list)

    unused_source_ids: list[str] = Field(default_factory=list)

    #Whether the report contains any citations
    has_citations: bool = False

    is_valid: bool = False