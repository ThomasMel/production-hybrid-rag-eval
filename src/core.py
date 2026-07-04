import time
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

class SerializedOllamaEmbeddings(OllamaEmbeddings):
    """
    Custom wrapper ensuring sequential chunk processing to prevent 
    threading collisions and runtime overhead on local deployment instances.
    """
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        print(f" -> Starting batch vectorization sequence for {len(texts)} chunks...")
        for i, text in enumerate(texts, 1):
            print(f"    [Vectorizing Chunk {i}/{len(texts)}]...", end="", flush=True)
            try:
                single_embedding = super().embed_documents([text])
                embeddings.append(single_embedding[0])
                print(" Success.")
                time.sleep(0.1)
            except Exception as e:
                print(f"\n !!! CRITICAL FAILURE on chunk {i}: {e}")
                raise e
        return embeddings

def build_in_memory_index(raw_text: str) -> FAISS:
    """Parses text chunks and compiles a high-performance in-memory FAISS index."""
    print("Step 2: Splitting text into semantic paragraphs...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.create_documents([raw_text])
    print(f" -> Successfully split into {len(chunks)} text chunks.")

    print("Step 3: Compiling FAISS index in system RAM...")
    embeddings = SerializedOllamaEmbeddings(model="nomic-embed-text")
    vector_db = FAISS.from_documents(documents=chunks, embedding=embeddings)
    return vector_db