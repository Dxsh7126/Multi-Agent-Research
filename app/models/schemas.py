from pydantic import BaseModel, Field

class GenerateRequest(BaseModel):

    agent_name: str = Field(
        min_length=1,
        description="Agent assigned to the request."
    )

    prompt: str = Field(
        min_length=1,
        max_length=10000,
        description="The research question or instruction."
    )


class GenerateResponse(BaseModel):

    agent_name: str
    provider: str
    model: str
    response: str