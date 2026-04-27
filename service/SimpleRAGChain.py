# This class is responsible for handling the retrieval and generation process in the RAG chain.
# It takes user input in the form of a query, retrieves relevant documents using the retriever
# and then generates a response using the language model based on the retrieved context.
# The invoke method returns a dictionary containing the generated answer and the source documents that were retrieved,
# which can be used to provide transparency and traceability in the RAG output page when users ask prompts based on the processed documents.
class SimpleRAGChain:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
    # The invoke method is responsible for handling the retrieval and generation process in the RAG chain.
    # It takes user input in the form of a query, retrieves relevant documents using the retriever, 
    # and then generates a response using the language model based on the retrieved context.
    # The method returns a dictionary containing the generated answer and the source documents that were retrieved, 
    # which can be used
    # to provide transparency and traceability in the RAG output 
    # page when users ask prompts based on the processed documents.
    def invoke(self, inputs):
        query = inputs.get("query", "")
        documents = self.retriever.invoke(query)
        context = "\n\n".join(doc.page_content for doc in documents)

        prompt = (
            "Answer the question using only the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        answer = self.llm.invoke(prompt)
        return {"result": answer, "source_documents": documents}