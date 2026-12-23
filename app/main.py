import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

def generate_response(prompt: str) -> str:
    """
    Send a prompt to Groq and return the generated text.
    
    Args:
        prompt: The user's research question.
        
    Returns:
        The language model's response as a string.
    """

    api_key = os.getenv("GROQ_API_KEY")

    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
    )

    if not api_key:
        raise ValueError("GROQ_API_KEY missing")

    client = Groq(api_key=api_key)

    completion = client.chat.completions.create(
        model=model,
        messages=[{
            "role":"system",
            "content":("You are a helpful AI research assistant.")
        },
        {"role":"user",
         "content":prompt
         }
    ],
    temperature=0.3 #Temp controls the randomness for research agents 0.2-0.3 is ideal, 1 is max randomness
)
    # We by default get one choice hence we use [0] we can get multiple choices and print them but only 1 needed
    response = completion.choices[0].message.content

    return response or ""

if __name__ == "__main__":
    question = "What is a multi-agent AI system?"
    answer = generate_response(question)

    print("AI RESPONSE: ",answer)