import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings, SentenceTransformerEmbeddings

# This class is responsible for creating a vector store from the processed documents using the specified embedding model
# It uses the SentenceTransformerEmbeddings to convert the documents into vector representations
# The create_Vector_Store method takes the processed documents as input and returns a vector store 
# that can be used for similarity search and retrieval in the RAG chain
# The vector store created by this class is essential for the RAG chain 
# to perform efficient retrieval of relevant documents based on user prompts and queries
class EmbeddingService:
    @staticmethod
    def create_Vector_Store(docs):
       
        embedding_model_name = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
        embeddings = SentenceTransformerEmbeddings(model_name=embedding_model_name)
        vector_store = FAISS.from_documents(docs, embeddings)
        return vector_store
