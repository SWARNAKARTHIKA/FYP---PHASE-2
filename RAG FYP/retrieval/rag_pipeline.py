from ingestion.embedder import Embedder
from ingestion.vectordb import VectorDB
from transformers import pipeline


class RAG:
    def __init__(self):
        # Load vector DB
        self.db = VectorDB.load("vectordb.pkl")

        # Load embedder
        self.embedder = Embedder()

        
        self.llm = pipeline(
            task="text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=150
        )

    def ask(self, query):
        print("\n🔎 Searching relevant chunks...")

        # Embed query
        query_embedding = self.embedder.embed([query])[0]

        # Retrieve top 5 chunks
        chunks = self.db.search(query_embedding, 5)

        print("\n================ INDIVIDUAL ANSWERS ================\n")

        individual_answers = []

        # -------- MAP STEP --------
        for i, chunk in enumerate(chunks, 1):
            prompt = f"""
Answer the question using ONLY the context below.

Context:
{chunk}

Question:
{query}

Answer:
"""
            output = self.llm(prompt)[0]["generated_text"].strip()

            print(f"Answer {i}:")
            print(output)
            print("-" * 60)

            individual_answers.append(output)

        # -------- REDUCE STEP --------
        summary_prompt = f"""
Combine the following answers into ONE clear, concise paragraph.

Answers:
{' '.join(individual_answers)}

Final Summary:
"""
        final_answer = self.llm(summary_prompt)[0]["generated_text"].strip()

        print("\n================ FINAL SUMMARY ================\n")
        print(final_answer)

        return final_answer


def main():
    rag = RAG()

    while True:
        query = input("\nAsk question (exit to stop): ").strip()
        if query.lower() == "exit":
            break

        rag.ask(query)


if __name__ == "__main__":
    main()
