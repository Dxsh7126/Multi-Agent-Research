
from unittest.mock import patch
from fastapi.testclient import TestClient
from app.main import app


# Create a test client without starting a real server.
client = TestClient(app)


def test_health_check():

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == {"status": "healthy"}


def test_missing_api_key():

    # Send a request without an API key.
    response = client.post(
        "/generate",
        json={
            "agent_name": "researcher",
            "prompt": "Explain RAG."
        }
    )

    # The request should be rejected.
    assert response.status_code == 401


def test_invalid_agent():

    # Send a request for an unknown agent.
    response = client.post(
        "/generate",
        headers={
            "X-Provider-API-Key": "dummy-key"
        },
        json={
            "agent_name": "nonexistent",
            "prompt": "Explain RAG."
        }
    )

    # The agent name should be rejected.
    assert response.status_code == 400


def test_generate_success():

    # Replace the LLM service with a fake response.
    with patch(
        "app.main.generate_for_agent",
        return_value="RAG retrieves external information."
    ) as mock_generate:

        # Send a valid request using a dummy key.
        response = client.post(
            "/generate",
            headers={
                "X-Provider-API-Key": "dummy-key"
            },
            json={
                "agent_name": "researcher",
                "prompt": "Explain RAG."
            }
        )

        # Verify successful generation.
        assert response.status_code == 200

        # Parse the JSON response.
        data = response.json()

        # Verify the selected model.
        assert data["model"] == "openai/gpt-oss-20b"

        # Verify the generated response.
        assert data["response"] == (
            "RAG retrieves external information."
        )

        # Verify that the service received the right inputs.
        mock_generate.assert_called_once_with(
            agent_name="researcher",
            prompt="Explain RAG.",
            api_key="dummy-key"
        )
