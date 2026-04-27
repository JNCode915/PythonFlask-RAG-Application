import os

from langchain_community.document_loaders import (
    CSVLoader,
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    UnstructuredExcelLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

from service.EmbeddingService import EmbeddingService
from service.RetreiverService import RetreiverService

#This class is responsible for processing the files and directories provided by the user,
# creating a vector store from the processed documents, and setting up the RAG chain for
# efficient retrieval of relevant information based on user prompts and queries.

class FileProcessService:
    chunk_size = int(os.getenv("CHUNK_SIZE", 1000))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 200))
    
    def __init__(self, file_processor):
        self.file_processor = file_processor

    # The load_Files_From_Directory method is responsible for loading files from the specified directory path,
    # supporting various file formats such as .txt, .csv, .pdf, .doc
    # and .xlsx. It uses appropriate loaders based on the file extension to read the content of the files and returns a list of documents that can be further processed for chunking and embedding.
    @staticmethod
    def load_Files_From_Directory(file_path):
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File not found: {file_path}")

            ext = os.path.splitext(file_path)[1].lower()

            if ext == ".txt":
                loader = TextLoader(file_path, encoding="utf-8")
            elif ext == ".csv":
                loader = CSVLoader(file_path, encoding="utf-8")
            elif ext == ".pdf":
                loader = PyPDFLoader(file_path)
            elif ext == ".docx":
                loader = Docx2txtLoader(file_path)
            elif ext == ".xlsx":
                loader = UnstructuredExcelLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {ext}")

            return loader.load()
        except Exception as e:
            print(f"Error processing file: {e}")
            return None
    
    # The chunk_Files method is responsible for splitting the loaded documents into smaller chunks based on the specified chunk size and overlap.
    # It uses the RecursiveCharacterTextSplitter to perform the chunking, which allows for efficient
    # handling of large documents while maintaining context. 
    # The method returns a list of document chunks that can be used for embedding and retrieval in the RAG chain.
    @staticmethod
    def chunk_Files(documents, chunk_size, chunk_overlap):
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            return text_splitter.split_documents(documents)
        except Exception as e:
            print(f"Error chunking documents: {e}")
            return None
        
    # The process_rag_content method is responsible for orchestrating the entire process of loading files, 
    # chunking them, creating a vector store, and setting up the retriever for the RAG chain.
    # It takes a file path as input, processes the content of the files in that path
    # and returns a retriever that can be used to fetch relevant information
    #  based on user prompts and queries in the RAG output page.
    @staticmethod
    def process_rag_content(file_path):
        documents = []

        if os.path.isdir(file_path):
            for root, _, files in os.walk(file_path):
                for name in files:
                    loaded_documents = FileProcessService.load_Files_From_Directory(
                        os.path.join(root, name)
                    )
                    if loaded_documents:
                        documents.extend(loaded_documents)
        else:
            loaded_documents = FileProcessService.load_Files_From_Directory(file_path)
            if loaded_documents:
                documents.extend(loaded_documents)

        if not documents:
            return None

        chunks = FileProcessService.chunk_Files(
            documents,
            FileProcessService.chunk_size,
            FileProcessService.chunk_overlap,
        )
        if chunks is None:
            return None
        vector_store = EmbeddingService.create_Vector_Store(chunks)
        if vector_store is None:
            return None
        retreiver = RetreiverService.create_Retriever(vector_store)
        if retreiver is None:
            return None
        return retreiver
