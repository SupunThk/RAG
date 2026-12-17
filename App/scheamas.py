from pydantic import BaseModel,EmailStr
import uuid

class createQuestion(BaseModel):
    question : str

class questionResponse(BaseModel):
    question : str
    answer : str

class authRequest(BaseModel):
    email:EmailStr
    password:str

class authResponce(BaseModel):
    token:str
