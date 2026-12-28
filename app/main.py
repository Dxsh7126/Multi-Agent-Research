from fastapi import FastAPI, HTTPException, Security
from fastapi.security import APIKeyHeader

from groq import AuthenticationError, RateLimitError, APIConnectionError, APIStatusError

from app.models.schemas import GenerateRequest, GenerateResponse
from app.config import get_agent_config
from app.services.llm_service import generate_for_agent
from app.models.research import ResearchReport, ResearchRequest
from app.services.research_service import research_question
import httpx
from fastapi.responses import JSONResponse
from app.exceptions import ExternalServiceError


app = FastAPI(
    title="Multi-Agent-Research",
    description="Multi-Agent Research and Evaluation Platform",
    version="0.2.0"
)

@app.exception_handler(ExternalServiceError)
async def external_service_error_handler(request,exc):

    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message}
    )

api_key_header = APIKeyHeader(
    name="X-Provider-API-Key",
    scheme_name="LLMProviderAPIKey",
    auto_error=False
)

search_api_key_header = APIKeyHeader(
    name="X-Search-API-Key",
    scheme_name="SearchProviderAPIKey",
    auto_error=False
)

@app.get("/health")
def health_check():
    return {"status":"healthy"}

@app.post("/generate",response_model=GenerateResponse)
def generate(request: GenerateRequest, api_key: str | None = Security(api_key_header)):

    if not api_key or not api_key.strip():
        raise HTTPException(status_code=401, detail="A provider API key is required.")

    try:
        config = get_agent_config(request.agent_name)

    except ValueError:
        raise HTTPException(status_code=400,detail="Unknown agent name.")

    try:
        result = generate_for_agent(
            agent_name=request.agent_name,
            prompt=request.prompt,
            api_key=api_key
        )

    except AuthenticationError:
        raise HTTPException(status_code=401,detail="Invalid provider API key.")

    except RateLimitError:
        raise HTTPException(status_code=429,detail="Provider rate limit exceeded.")

    except APIConnectionError:
        raise HTTPException(status_code=502,detail="Unable to connect to the LLM provider.")

    except APIStatusError:
        raise HTTPException(status_code=502,detail="The LLM provider returned an error.")


    return GenerateResponse(
        agent_name=request.agent_name,
        provider=config.provider,
        model=config.model,
        response=result
    )

@app.post("/research",response_model=ResearchReport)
def research(request: ResearchRequest, llm_api_key: str | None = Security(api_key_header),search_api_key: str | None = Security(search_api_key_header)):

    if not llm_api_key or not llm_api_key.strip():
        raise HTTPException(status_code=401, detail = "An LLM API key is required.")

    if not search_api_key or not search_api_key.strip():
        raise HTTPException(status_code=401,detail="A search API key is required.")

    try:
        return research_question(
            query=request.query,
            llm_api_key=llm_api_key,
            search_api_key=search_api_key,
            max_results=request.max_results,
            search_depth=request.search_depth
        )

    except ValueError:
        raise HTTPException(status_code=422, detail="Research could not be completed with the available evidence.")

    except AuthenticationError:
        raise HTTPException(status_code=401,detail="Invalid LLM provider API key.")

    except RateLimitError:
        raise HTTPException(status_code=429, detail="LLM provider rate limit exceeded.")
    
    except APIStatusError:
        raise HTTPException(status_code=502,detail="The LLM provider returned an error.")

    except httpx.TimeoutException:
        raise HTTPException(status_code=504,detail="Search provider request timed out.")

    except httpx.RequestError:
        raise HTTPException(status_code=502,detail="Unable to connect to the search provider.")

    except httpx.HTTPStatusError as error:
        status = error.response.status_code

        if status in (401,403):
            raise HTTPException(status_code=401,detail="Search provider credentials were rejected.")

        if status == 429:
            raise HTTPException(status_code=429,detail="Search provider rate limit exceeded.")

        raise HTTPException(status_code=502,detail="The search provider returned an error.")

# import os
# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()

# def generate_response(prompt: str) -> str:
#     """
#     Send a prompt to Groq and return the generated text.
    
#     Args:
#         prompt: The user's research question.
        
#     Returns:
#         The language model's response as a string.
#     """

#     api_key = os.getenv("GROQ_API_KEY")

#     model = os.getenv(
#         "GROQ_MODEL",
#         "openai/gpt-oss-20b",
#     )

#     if not api_key:
#         raise ValueError("GROQ_API_KEY missing")

#     client = Groq(api_key=api_key)

#     completion = client.chat.completions.create(
#         model=model,
#         messages=[{
#             "role":"system",
#             "content":("You are a helpful AI research assistant.")
#         },
#         {"role":"user",
#          "content":prompt
#          }
#     ],
#     temperature=0.3 #Temp controls the randomness for research agents 0.2-0.3 is ideal, 1 is max randomness
# )
#     # We by default get one choice hence we use [0] we can get multiple choices and print them but only 1 needed
#     response = completion.choices[0].message.content

#     return response or ""

# if __name__ == "__main__":
#     question = "What is a multi-agent AI system?"
#     answer = generate_response(question)

#     print("AI RESPONSE: ",answer)