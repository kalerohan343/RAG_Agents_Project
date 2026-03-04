import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from vector_db import get_local_content
from web_agent import get_web_content
from router import check_local_knowledge

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0,
    max_tokens=500
)

def generate_final_answer(query, context):
    """Generate final answer using LLM"""
    messages = [
        (
            "system",
            "You are a helpful assistant. Use the provided context to answer the query accurately.",
        ),
        ("system", f"Context: {context}"),
        ("human", query),
    ]
    response = llm.invoke(messages)
    return response.content

def process_query(query, vector_db, local_context):
    """Main function to process user query"""
    print(f"Processing query: {query}")
    
    # Step 1: Check if we can answer from local knowledge
    can_answer_locally = check_local_knowledge(query, local_context)
    print(f"Can answer locally: {can_answer_locally}")
    
    # Step 2: Get context either from local DB or web
    if can_answer_locally:
        context = local_context
    else:
        context = get_web_content(query)
    
    # Step 3: Generate final answer
    final_answer = generate_final_answer(query, context)
    return final_answer

