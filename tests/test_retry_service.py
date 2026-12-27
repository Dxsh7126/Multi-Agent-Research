
from app.services.retry_service import generate_with_citation_retry
from app.models.evidence import ResearchEvidence


def make_evidence() -> list[ResearchEvidence]:

    # Return one usable source for testing.
    return [
        ResearchEvidence(
            source_id="S001",
            title="Example",
            url="https://example.com",
            content="Relevant research evidence.",
            evidence_type="snippet",
            extraction_success=False,
        )
    ]


def test_valid_report_does_not_retry():

    # Track all prompts sent to the generator.
    prompts = []

    # Return a report with a valid citation.
    def fake_generate(prompt):
        prompts.append(prompt)
        return "Research findings [S001]."

    # Generate with citation validation.
    result = generate_with_citation_retry(
        prompt="Research this topic.",
        evidence=make_evidence(),
        generate_fn=fake_generate,
    )

    # The initial generation was sufficient.
    assert len(prompts) == 1
    assert result.retries_used == 0
    assert result.succeeded is True


def test_missing_citations_triggers_retry():

    # Track the number of generation calls.
    calls = []

    # Return an uncited report, then a cited report.
    def fake_generate(prompt):
        calls.append(prompt)

        if len(calls) == 1:
            return "Research findings without citations."

        return "Research findings [S001]."

    # Execute the retry workflow.
    result = generate_with_citation_retry(
        prompt="Research this topic.",
        evidence=make_evidence(),
        generate_fn=fake_generate,
    )

    # One initial generation and one retry.
    assert len(calls) == 2
    assert result.retries_used == 1
    assert result.succeeded is True

    # The final report should be cited.
    assert "[S001]" in result.report


def test_invalid_source_id_triggers_retry():

    # Store the generated prompts.
    calls = []

    # First generate an invalid source ID.
    def fake_generate(prompt):
        calls.append(prompt)

        if len(calls) == 1:
            return "Unsupported citation [S999]."

        return "Corrected citation [S001]."

    # Execute citation-aware generation.
    result = generate_with_citation_retry(
        prompt="Research this topic.",
        evidence=make_evidence(),
        generate_fn=fake_generate,
    )

    # Verify the retry corrected the source ID.
    assert result.retries_used == 1
    assert result.succeeded is True

    # Verify feedback included the invalid ID.
    assert "S999" in calls[1]


def test_retry_limit_is_respected():

    # Track how many times the LLM is called.
    calls = []

    # Always return an uncited report.
    def fake_generate(prompt):
        calls.append(prompt)
        return "Uncited research report."

    # Attempt generation with a single retry.
    result = generate_with_citation_retry(
        prompt="Research this topic.",
        evidence=make_evidence(),
        generate_fn=fake_generate,
        max_retries=1,
    )

    # Only two generations are allowed.
    assert len(calls) == 2

    # The retry was exhausted.
    assert result.retries_used == 1
    assert result.succeeded is False

    # Final validation must still show failure.
    assert result.citation_validation.is_valid is False


def test_zero_retries():

    # Count generator calls.
    calls = []

    # Return an uncited report.
    def fake_generate(prompt):
        calls.append(prompt)
        return "No citations."

    # Disable retries.
    result = generate_with_citation_retry(
        prompt="Research this topic.",
        evidence=make_evidence(),
        generate_fn=fake_generate,
        max_retries=0,
    )

    # Only the initial generation should occur.
    assert len(calls) == 1
    assert result.retries_used == 0
    assert result.succeeded is False
