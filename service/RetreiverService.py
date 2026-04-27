import os

from langchain_google_genai import GoogleGenerativeAI

from service.SimpleRAGChain import SimpleRAGChain



genAI_Model_Name = os.getenv("GENAI_MODEL_NAME", "gemini-3-flash-preview")

# This class is responsible for processing the files and directories provided by the user,
# creating a vector store from the processed documents, and setting up the RAG chain for
# efficient retrieval of relevant information based on user prompts and queries.    
class RetreiverService:
    @staticmethod
    def create_Retriever(vector_store):
        api_key = os.getenv("GOOGLE_API_KEY")
        rag_model = GoogleGenerativeAI(model=genAI_Model_Name, google_api_key=api_key)
        retriever = vector_store.as_retriever()
        return SimpleRAGChain(retriever, rag_model)
