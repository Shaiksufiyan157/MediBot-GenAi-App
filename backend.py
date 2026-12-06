from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_cohere import CohereRerank
from tools.retrieval import hybrid_search
import os
import certifi
from typing import TypedDict, Annotated,List,Dict
import operator
import uuid

# import psycopg
# from psycopg.rows import dict_row


from langgraph.graph import StateGraph, START, END
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


load_dotenv()

prompt=ChatPromptTemplate.from_template(
        """
        You are an expert AI system designer
        Answer the question using only the context below
        If you dont know the answer or dont have any context just say i dont have enough context to explain
        Note: You should not explicitly say that you refering the context, just assume this is your internal knowledge
        Dont should not say words like based on provided information or refering below text.
        Context:{context}
        Question:{question}
        """
    )

llm=ChatGroq(model="qwen/qwen3.8-27b",
            api_key=os.getenv("GROQ_APIKEY"))

chain=prompt | llm

reranker = CohereRerank(model="rerank-english-v3.0", top_n=3)


class MedicalState(TypedDict):
    query:str
    answer:str
    retrieved_docs:List[Document]
    reranked_docs:List[Document]
    context:str
    sources:List[Dict]
    
    
    



def retrieve_docs(state:MedicalState):
    query=state["query"]
    retrieved_docs=hybrid_search(query=query)
    return {
        "retrieved_docs":retrieved_docs
    }

def reranker_docs(state:MedicalState):
    query=state["query"]
    retrieved_docs=state["retrieved_docs"]
    reranked_docs = reranker.compress_documents(retrieved_docs, query)
    return {
        "reranked_docs":reranked_docs
    }
def get_context(state:MedicalState):
    reranked_docs=state["reranked_docs"]
    context="\n\n".join([d.page_content for d in reranked_docs[:3]])
    return {
        "context":context
    }
    
def run_llm(state:MedicalState):
    context=state["context"]
    query=state["query"]
    state["sources"]=[d.metadata for d in state["reranked_docs"]]
    answer=chain.invoke({
        "question":query,
        "context":context
        })
    
    return {
        "answer":answer.content,
        "sources":state["sources"]
        }
    
# print(run_llm("what are the symptoms of coughs"))



graph = StateGraph(MedicalState)

graph.add_node("retrieve_docs",retrieve_docs)
graph.add_node("reranker_docs",reranker_docs)
graph.add_node("get_context",get_context)
graph.add_node("run_llm",run_llm)

graph.add_edge(START,"retrieve_docs")
graph.add_edge("retrieve_docs","reranker_docs")
graph.add_edge("reranker_docs","get_context")
graph.add_edge("get_context","run_llm")
graph.add_edge("run_llm",END)

medical_graph=graph.compile()

def run_medical_agent(query:str):
    result=medical_graph.invoke(
        {
        "query":query,
        }
    )
    final_answer={"answer":result["answer"],"sources":result["sources"]}
    return final_answer