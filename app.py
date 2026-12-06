# # import spaces
# import gradio as gr
# from src.helper import download_hugging_face_embeddings
# from langchain_pinecone import PineconeVectorStore
# from langchain_classic.chains import create_retrieval_chain
# from langchain_classic.chains.combine_documents import create_stuff_documents_chain
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_openrouter import ChatOpenRouter
# from src.prompt import *
# from dotenv import load_dotenv
# import os




# load_dotenv()

# OPENROUTER_API_KEY=os.environ.get("OPENROUTER_API_KEY")
# PINECONE_API_KEY=os.environ.get('PINECONE_API_KEY')


# os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
# os.environ["OPENROUTER_API_KEY"] = OPENROUTER_API_KEY

# embeddings=download_hugging_face_embeddings()

# index_name="medicalbot"

# docsearch=PineconeVectorStore.from_existing_index(
#     index_name=index_name,
#     embedding=embeddings
# )

# retriever=docsearch.as_retriever(search_type="similarity",search_kwargs={"k":3})

# llm=ChatOpenRouter(    
#     model="nvidia/nemotron-3-ultra-550b-a55b:free",
#     temperature=0.8,
#     )

# prompt=ChatPromptTemplate.from_messages(
#     [
#         ("system",system_prompt),
#         ("human","{input}")
#     ]
# )



# question_answer_chain=create_stuff_documents_chain(llm,prompt)
# rag_chain=create_retrieval_chain(retriever,question_answer_chain)
    
# # Gradio chat function
# @spaces.GPU
# def medical_chat(message, history):
#     if not message.strip():
#         return "Please enter a question."

#     try:
#         response = rag_chain.invoke({"input": message})
#         return response["answer"]

#     except Exception as e:
#         print(f"Chat error: {e}")
#         return "Sorry, something went wrong while processing your question."
   
# # Gradio interface
# demo = gr.ChatInterface(
#     fn=medical_chat,
#     title="🩺 MediBot - Medical Assistant",
#     description=(
#         "Ask medical questions and get answers "
#         "powered by Retrieval-Augmented Generation."
#     ),
#     chatbot=gr.Chatbot(
#         height=500,
#         placeholder="Ask MediBot a medical question..."
#     ),
#     textbox=gr.Textbox(
#         placeholder="Enter your question...",
#         container=False
#     ),
#     examples=[
#         "What are the symptoms of diabetes?",
#         "What causes high blood pressure?",
#         "How can I improve my sleep?"
#     ]
# )

# if __name__ == "__main__":
#     demo.launch(server_name="0.0.0.0",
#     server_port=7860)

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
def ask_ai(request_data:MedicalRequest):
    try:
        user_query=request_data.query
        result=run_medical_agent(query=user_query)
        return {"answer":result["answer"],"sources":result["sources"]}
    except Exception as e:
        return {"error":"something went wrong"}
    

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
        
