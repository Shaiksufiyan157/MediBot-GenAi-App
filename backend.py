from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_cohere import CohereRerank
from tools.retrieval import hybrid_search
import os
import certifi
from typing import TypedDict, Annotated,List,Dict
import operator
import uuid
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory


# import psycopg
# from psycopg.rows import dict_row
WINDOW_K = 3
memory=ConversationBufferMemory(k=3,return_messages=True)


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

prompt=ChatPromptTemplate.from_messages([
        (        """
        You are an expert AI system designer
        Analyze the previous chat first to get the context of the conversation, if there is a follow up question from 
        the previous conversation dont refer to the new context given. 
        Answer the question using only the context below or if there is a historical chat or user conversation 
        use that previous context to answer the followup questions of the user 
        If you dont know the answer or dont have any context just say i dont have enough context to explain
        Note: You should not explicitly say that you refering the context, just assume this is your internal knowledge
        Dont should not say words like based on provided information or refering below text.
        Context:{context}

        """),
        MessagesPlaceholder(variable_name="history"),
        ("human","{question}"),
            ]
    )
query_enhancer_prompt=ChatPromptTemplate.from_messages([
  (  """
    You are a query enhancer analyze the previous conversation if it exist.
    After analyzing the conversation enhance the current query and 
    provide enough context to the query to retrieve the correct document.
  
    """
    ),
    MessagesPlaceholder(variable_name="history"),
        ("human","{question}"),
  
])
#   At last make the query rich so that retriever can pick the correct document.

llm=ChatGroq(model="qwen/qwen3.8-27b",
            api_key=os.getenv("GROQ_APIKEY"))

chain=(RunnablePassthrough.assign(
    history=lambda x: x["history"][-(WINDOW_K * 2):] if WINDOW_K > 0 else []
)
      | prompt
      | llm
      | StrOutputParser()
)
query_chain=(RunnablePassthrough.assign(
    history=lambda x: x["history"][-(WINDOW_K * 2):] if WINDOW_K > 0 else []
)
      | query_enhancer_prompt
      | llm
      | StrOutputParser()
)
store: dict[str, InMemoryChatMessageHistory] = {}
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]
chain_with_memory = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)

chain_with_memory_query_enhancer = RunnableWithMessageHistory(
    query_chain,
    get_session_history,
    input_messages_key="question",
    history_messages_key="history",
)

config = {"configurable": {"session_id": "session_1"}}

reranker = CohereRerank(model="rerank-english-v3.0", top_n=3)


class MedicalState(TypedDict):
    query:str
    answer:str
    retrieved_docs:List[Document]
    reranked_docs:List[Document]
    context:str
    sources:List[Dict]
    enhanced_query:str
    
    
    



def retrieve_docs(state:MedicalState):
    query=state["query"]
    retrieved_docs=hybrid_search(query=query)
    return {
        "retrieved_docs":retrieved_docs
    }
def query_enhancer(state:MedicalState):
    query=state["query"]
    enhanced_query=chain_with_memory_query_enhancer.invoke({
        "question":query
    },config=config)
    # state["enhanced_query"]=enhanced_query
    return{
        "enhanced_query":enhanced_query
    }
def reranker_docs(state:MedicalState):
    query=state["enhanced_query"]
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
    config = {"configurable": {"session_id": "session_1"}}
    answer=chain_with_memory.invoke({
        "question":query,
        "context":context
        },config=config)
    # memory.save_context({"input":query,"output":answer})
    return {
        "answer":answer,
        "sources":state["sources"]
        }
    
# print(run_llm("what are the symptoms of coughs"))



graph = StateGraph(MedicalState)

graph.add_node("retrieve_docs",retrieve_docs)
graph.add_node("reranker_docs",reranker_docs)
graph.add_node("get_context",get_context)
graph.add_node("run_llm",run_llm)
graph.add_node("query_enhancer",query_enhancer)

graph.add_edge(START,"query_enhancer")
graph.add_edge("query_enhancer","retrieve_docs")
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