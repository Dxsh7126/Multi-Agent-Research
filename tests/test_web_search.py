
from unittest.mock import patch, MagicMock
from app.tools.web_search import search_web


def test_search_web_success():

    # Create a simulated Tavily HTTP response.
    mock_response = MagicMock()

    # Define the fake response body.
    mock_response.json.return_value = {
        "results": [
            {
                "title": "Introduction to RAG",
                "url": "https://example.com/rag",
                "content": "RAG combines retrieval and generation.",
                "score": 0.95
            }
        ]
    }

    # Replace the actual HTTP request with a mock.
    with patch(
        "app.tools.web_search.httpx.post",
        return_value=mock_response
    ) as mock_post:

        result = search_web(
            query="What is RAG?",
            api_key="dummy-key",
            max_results=3
        )

        # Verify one result was returned.
        assert len(result.results) == 1

        # Verify our source ID assignment.
        assert result.results[0].source_id == "S001"

        # Verify the source title.
        assert result.results[0].title == (
            "Introduction to RAG"
        )

        # Verify the normalized snippet.
        assert result.results[0].snippet == (
            "RAG combines retrieval and generation."
        )

        # Verify the HTTP request was made once.
        mock_post.assert_called_once()
