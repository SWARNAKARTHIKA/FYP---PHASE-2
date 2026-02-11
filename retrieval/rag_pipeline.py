from ingestion.embedder import Embedder
from ingestion.vectordb import VectorDB
from transformers import pipeline


class RAG:

    def __init__(self):
        self.db = VectorDB.load("vectordb.pkl")

        self.embedder = Embedder()

        self.llm = pipeline(
    "text-generation",
    model="google/flan-t5-base",
    max_new_tokens=300
)


    def ask(self, query):

        query_embedding = self.embedder.embed([query])[0]

        chunks = self.db.search(query_embedding, 5)

        context = "\n\n".join(chunks)

        prompt = f"""
Answer ONLY using context.

Context:
{context}

Question:
{query}
"""

        result = self.llm(prompt)[0]["generated_text"]

        return result


def main():
    rag = RAG()

    while True:
        q = input("\nAsk question (exit to stop): ")

        if q == "exit":
            break

        print("\nAnswer:\n")
        print(rag.ask(q))


if __name__ == "__main__":
    main()
