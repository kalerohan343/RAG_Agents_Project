from vector_db import setup_vector_db, get_local_content
from web_agent import get_web_content
from answer_generator import generate_final_answer, process_query

def main():
    # Step 1: Build vector DB from your PDF
    vector_db = setup_vector_db("knowledge.pdf")
    print("✅ Agentic RAG system ready. Type 'exit' to quit.\n")

    # Step 2: Interactive loop
    while True:
        query = input("Ask a question: ")
        if query.lower() == "exit":
            print("👋 Goodbye!")
            break

        # Step 3: Get local context
        local_context = get_local_content(vector_db, query)

        # Step 4: Process query through full pipeline
        final_answer = process_query(query, vector_db, local_context)

        # Step 5: Show answer
        print("\n💡 Final Answer:")
        print(final_answer)
        print("\n---\n")

if __name__ == "__main__":
    main()