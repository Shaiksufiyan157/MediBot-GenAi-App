from pathlib import Path
import traceback
import uvicorn
from fastapi import FastAPI,Request
from fastapi.responses import  HTMLResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from backend import run_medical_agent



BASE_DIR=Path(__file__).resolve().parent

app=FastAPI(
    title=" MED.AI",
    description="LangGraph Agent for Medical Assistant built with FastAPI",
    version="1.0.0"
)
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR/"static")),
    name="static"
)
templates=Jinja2Templates(
    directory=str(BASE_DIR/"templates")
)

class MedicalRequest(BaseModel):
    query:str
    
    
@app.get("/",response_class=HTMLResponse)
async def home(request:Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )
    

@app.post("/chat")
async def ask_ai(request_data:MedicalRequest):
    try:
        user_query=request_data.query
        result=run_medical_agent(query=user_query)
        return {"answer":result["answer"],"sources":result["sources"]}
    except Exception as e:
        return {"error":"something went wrong"}
    
@app.get("/health")
def health():
    return {"success":"True"}
@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})    
if __name__=="__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )
        
