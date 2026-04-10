import os
import glob
from dotenv import load_dotenv
load_dotenv()

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline as hf_pipeline

class RAGPipeline:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        self.vector_store = None
        
        # Load local embeddings for free & fast embedding calculation
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # Initialize a local HuggingFace text-generation model (no API key needed)
        print("Loading local LLM (SmolLM2-135M)... This may take a moment on first run.")
        self.generator = hf_pipeline(
            "text-generation",
            model="HuggingFaceTB/SmolLM2-135M-Instruct",
            max_new_tokens=256
        )

    def ingest_documents(self):
        """Loads and chunks documents from the data directory."""
        documents = []
        for filepath in glob.glob(os.path.join(self.data_dir, "*.txt")):
            loader = TextLoader(filepath, encoding='utf-8')
            documents.extend(loader.load())
            
        print(f"Loaded {len(documents)} documents.")
        
        # Chunking Strategy: max length 500 characters, overlap 50 to maintain context
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_documents(documents)
        
        print(f"Split into {len(chunks)} chunks.")
        
        # Store in FAISS Vector Store
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)

    def answer_question(self, query):
        """Retrieves context and generates an answer."""
        if not self.vector_store:
            raise ValueError("Vector store is not initialized. Run ingest_documents first.")

        # Retrieval strategy: fetch top 3 most similar chunks
        retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})

        # Manually retrieve documents
        docs = retriever.invoke(query)
        context_text = "\n\n".join([doc.page_content for doc in docs])

        # Define prompt for the local model
        prompt = (
            f"Answer the question based only on the following context.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

        result = self.generator(prompt)
        answer = result[0]["generated_text"]
        
        return {
            "answer": answer,
            "context": [doc.page_content for doc in docs]
        }

if __name__ == "__main__":
    # Test script if executed directly
    pipeline = RAGPipeline()
    pipeline.ingest_documents()
    
    print("\n🍄 Welcome to the Mushroom Cultivation RAG System! 🍄")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        user_query = input("Ask a question: ")
        if user_query.lower() in ['exit', 'quit']:
            break
        
        if not user_query.strip():
            continue
            
        print("Thinking...")
        res = pipeline.answer_question(user_query)
        print("\n=== Answer ===")
        print(res["answer"])
        print("==============\n")
