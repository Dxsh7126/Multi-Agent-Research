
# Import mock utilities.
from unittest.mock import patch, MagicMock

# Import Pytest.
import pytest

# Import our search-result model.
from app.models.search import SearchResult

# Import the extractor and URL validator.
from app.tools.content_extractor import (
    extract_content,
    validate_public_url,
)


def test_reject_localhost():

    # Localhost should never be fetched.
    with pytest.raises(ValueError):
        validate_public_url(
            "https://localhost/admin"
        )


def test_reject_ip_address():

    # Direct IP-address URLs are disallowed.
    with pytest.raises(ValueError):
        validate_public_url(
            "https://127.0.0.1/private"
        )


def test_extract_content_success():

    # Create a simulated search result.
    source = SearchResult(
        source_id="S001",
        title="RAG Guide",
        url="https://example.com/rag",
        snippet="RAG overview"
    )

    # Create a fake HTTP response.
    mock_response = MagicMock()

    # Configure the HTTP response metadata.
    mock_response.status_code = 200
    mock_response.headers = {
        "content-type": "text/html"
    }
    mock_response.encoding = "utf-8"

    # Simulate a small HTML response.
    mock_response.iter_bytes.return_value = [
        b"<html><body>RAG article</body></html>"
    ]

    # Configure the streaming context manager.
    mock_stream = MagicMock()
    mock_stream.__enter__.return_value = mock_response

    # Configure the HTTP client context manager.
    mock_client = MagicMock()
    mock_client.stream.return_value = mock_stream

    # Mock HTTPX and Trafilatura.
    with patch(
        "app.tools.content_extractor.httpx.Client"
    ) as mock_client_class:

        # Return the fake HTTP client.
        mock_client_class.return_value.__enter__.return_value = (
            mock_client
        )

        with patch(
            "app.tools.content_extractor.trafilatura.extract",
            return_value="RAG retrieves external knowledge."
        ):

            # Execute the extraction function.
            result = extract_content(source)

    # Verify extraction succeeded.
    assert result.extraction_success is True

    # Verify the extracted content.
    assert result.content == (
        "RAG retrieves external knowledge."
    )

    # Verify the character count.
    assert result.character_count == len(result.content)


def test_extraction_rejects_invalid_url():

    # Create a source pointing to a local address.
    source = SearchResult(
        source_id="S002",
        title="Private Page",
        url="https://localhost/private",
        snippet="Should not be retrieved"
    )

    # Attempt extraction without making a network call.
    with patch(
        "app.tools.content_extractor.httpx.Client"
    ) as mock_client:

        result = extract_content(source)

        # Ensure no HTTP client was created.
        mock_client.assert_not_called()

    # Confirm that extraction failed safely.
    assert result.extraction_success is False
