from pydantic import BaseModel, Field
from typing import Any

class AnalyzeInput(BaseModel):
    video_url: str
    exercise: str = Field(examples=["squat", "pushup", "pullup"])

class JobOut(BaseModel):
    job_id: str
    status: str

class AnalysisOut(BaseModel):
    id: str
    job_id: str
    exercise: str
    reps: int | None
    score: float | None
    details: dict[str, Any] | None
