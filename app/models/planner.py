from pydantic import BaseModel, Field, field_validator

class ResearchPlan(BaseModel):

    tasks: list[str] = Field(min_length=2, max_length=6)

    @field_validator("tasks")
    @classmethod
    def validate_tasks(cls, tasks: list[str]) -> list[str]:

        cleaned_tasks = []

        for task in tasks:

            cleaned_task = task.strip()

            if not cleaned_task:
                raise ValueError("Research tasks cannot be empty.")

            if len(cleaned_task) < 10:
                raise ValueError("Each research task must contain at least 10 characters.")

            cleaned_tasks.append(cleaned_task)

        return cleaned_tasks