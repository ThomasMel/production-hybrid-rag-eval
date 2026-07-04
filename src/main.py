import os
import sys

from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

# Setup paths relative to the project structure
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(BASE_DIR, "data", "company_report.txt")

# Ensure the root directory is accessible for module imports
sys.path.append(BASE_DIR)
from src.core import build_in_memory_index


def run_complete_rag_pipeline():
    # 1. Ingest Data
    print("Step 1: Reading raw report text...")
    if not os.path.exists(DATA_FILE):
        print(f"Error: Could not find {DATA_FILE}")
        return

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 2. Build Vector Index using the core engine
    vector_db = build_in_memory_index(raw_text)

    # 3. Retrieval
    user_query = "What were the specific logistics expenditures or operational costs?"
    print(f"\nStep 4: Retrieving context for query: '{user_query}'...")
    matched_docs = vector_db.similarity_search(user_query, k=2)
    context_block = "\n\n".join([doc.page_content for doc in matched_docs])

    # 4. Generation Phase
    print("Step 5: Synthesizing final answer with local LLM...")
    template = """You are a precise financial analysis assistant. Answer the question based strictly on the provided context below. If the answer cannot be determined from the context, say "Context insufficient".

---
RETRIEVED CONTEXT:
{context}
---

QUESTION: {question}

ANSWER:"""

    prompt = PromptTemplate(template=template, input_variables=["context", "question"])
    formatted_prompt = prompt.format(context=context_block, question=user_query)

    # Invoke your generative model
    llm = OllamaLLM(model="qwen3:4b", temperature=0.0)
    response = llm.invoke(formatted_prompt)

    print("\n==================== LLM RESPONSE ====================")
    print(response)
    print("======================================================")


if __name__ == "__main__":
    run_complete_rag_pipeline()
