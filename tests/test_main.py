#This file is for testing API call without actually calling the real API to reduce cost

from unittest.mock import patch, MagicMock
from app.main import generate_response

def test_generate_response():

    with patch("app.main.Groq") as mock_groq:

        #Create a simulated API response
        mock_completion = MagicMock()

        #Mock answer from the AI
        mock_completion.choices[0].message.content = (
            "A multi-agent system uses multiple AI agents."
        )

        #Whenever groq completion method called, the function receives mock_completion 
        mock_groq.return_value.chat.completions.create.return_value=(
            mock_completion
        )

        #Provide dummy key
        with patch.dict(
            "os.environ",
            {"GROQ_API_KEY":"test-key"}
        ):

            result = generate_response("What is multi-agent AI?")

            #Verify function returned the expected text, done by assert
            assert "multiple AI agents" in result


            #Verify groq API method was invoked
            mock_groq.return_value.chat.completions.create.assert_called_once()


