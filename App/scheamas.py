from pydantic import BaseModel

class createQuestion(BaseModel):
    question : str

class questionResponse(BaseModel):
    question : str
    answer : str