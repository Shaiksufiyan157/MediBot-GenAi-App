from langchain_huggingface import HuggingFaceEmbeddings,HuggingFaceEndpointEmbeddings
from langchain_pinecone import PineconeVectorStore, PineconeSparseVectorStore
from langchain_pinecone.embeddings import PineconeSparseEmbeddings
from pinecone import Pinecone, ServerlessSpec
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.embeddings import FastEmbedEmbeddings
import os

from dotenv import load_dotenv



load_dotenv()
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))



dense_index_name = "medical-ai-agent"
# sparse_index_name="medrag-sparse"

# sparse_index = pc.Index(sparse_index_name)
def load_dense_embedding_model():
    embeddings=FastEmbedEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2',
        cache_dir="/tmp/fastembed",
        )
    return embeddings

def get_dense_vector_store():
    embeddings=load_dense_embedding_model()
    vectorstore=PineconeVectorStore.from_existing_index(
    index_name=dense_index_name,
    embedding=embeddings
    )
    return vectorstore.as_retriever(search_kwargs={"k":4})

def get_sparse_vectore_store():
    embeddings = PineconeSparseEmbeddings(model="pinecone-sparse-english-v0")
    sparse_vectorestore= PineconeSparseVectorStore(
    index=pc.Index("medrag-sparse"),
    embedding=embeddings,
)
    return sparse_vectorestore.as_retriever(search_kwargs={"k": 4})


def create_retrieval():
    dense_retriever=get_dense_vector_store()
    sparse_retriever=get_sparse_vectore_store()
    hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.7, 0.3],
)
    return hybrid_retriever


def hybrid_search(query:str):
    hybrid_retriever=create_retrieval()
    docs=hybrid_retriever.invoke(query)
    return docs



