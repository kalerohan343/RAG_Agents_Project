# Agentic RAG System

An intelligent Question-Answering system that combines local PDF knowledge base with web search capabilities using AI agents.

## Overview

This project implements an **Agentic RAG (Retrieval-Augmented Generation)** system that:

1. **Loads and indexes PDF documents** into a vector database for semantic search
2. **Intelligently routes queries** to determine if they can be answered from local knowledge
3. **Falls back to web search** using AI agents when local knowledge is insufficient
4. **Generates final answers** using Large Language Models

## Architecture & Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                               │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Router (check_local_knowledge)               │
│              Uses Groq LLM to determine answer source           │
└─────────────────────────────────────────────────────────────────┘
                    │                           │
                    ▼                           ▼
         ┌──────────────────┐        ┌──────────────────┐
         │  Local Knowledge │        │   Web Agents     │
         │  (FAISS + PDF)   │        │  (CrewAI)        │
         └──────────────────┘        └──────────────────┘
                    │                           │
                    └───────────┬───────────────┘
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│              Answer Generator (Groq LLM)                        │
│         Combines context and generates final answer            │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                        Final Answer                             │
└─────────────────────────────────────────────────────────────────┘
```

### Component Details

| Component | File | Description |
|-----------|------|-------------|
| Vector DB | `vector_db.py` | Loads PDF, creates embeddings, stores in FAISS |
| Router | `router.py` | Determines if query can be answered from local context |
| Web Agent | `web_agent.py` | CrewAI agents for web search and scraping |
| Answer Generator | `answer_generator.py` | Generates final answer using Groq LLM |
| Main | `main.py` | Orchestrates the entire workflow |

## Prerequisites

- Python 3.10+
- API keys (see setup below)

## Installation

1. **Clone the repository** and navigate to the project directory:
   ```bash
   cd RAG_Agents_Project
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Environment Setup

Create a `.env` file in the project root with the following variables:

```env
# Required for Answer Generation & Routing (Groq Llama model)
GROQ_API_KEY=your_groq_api_key_here

# Required for Web Search Agents (CrewAI with Gemini)
GEMINI=your_gemini_api_key_here

# Required for Web Search (SerperDevTool)
SERPER_API_KEY=your_serper_api_key_here
```

### Getting API Keys

1. **GROQ_API_KEY**: Get from [Groq Console](https://console.groq.com/)
2. **GEMINI**: Get from [Google AI Studio](https://aistudio.google.com/app/apikey)
3. **SERPER_API_KEY**: Get from [Serper Dev](https://serper.dev/)

## Project Structure

```
RAG_Agents_Project/
├── .env                 # Environment variables (create this)
├── .gitignore           # Git ignore rules
├── main.py              # Main entry point
├── vector_db.py         # Vector database setup and retrieval
├── web_agent.py         # Web search/scraping agents
├── answer_generator.py  # Answer generation logic
├── router.py            # Query routing logic
├── requirements.txt     # Python dependencies
├── knowledge.pdf        # Your PDF knowledge base
└── README.md            # This file
```

## Usage

### Basic Usage

Run the main script:
```bash
python main.py
```

The system will:
1. Load and index your PDF (`knowledge.pdf`) into the vector database
2. Display a prompt: `Ask a question:`
3. Process your query through the full pipeline
4. Return the final answer

### Example Session

```
✅ Agentic RAG system ready. Type 'exit' to quit.

Ask a question: What is machine learning?
Processing query: What is machine learning?
Can answer locally: yes

💡 Final Answer:
Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed...

---

Ask a question: What is the latest news about AI?
Processing query: What is the latest news about AI?
Can answer locally: no

💡 Final Answer:
[Web search results about latest AI news...]

---

Ask a question: exit
👋 Goodbye!
```

### Customizing the PDF

To use a different PDF file:

1. Place your PDF in the project directory
2. Modify `main.py` to point to your PDF:
   ```python
   vector_db = setup_vector_db("your_file.pdf")
   ```

## How It Works

### Step 1: Vector Database Setup
- Loads PDF using `PyPDFLoader`
- Splits text into chunks (1000 chars, 50 overlap)
- Creates embeddings using `HuggingFaceEmbeddings` (all-mpnet-base-v2)
- Stores in FAISS vector database

### Step 2: Query Routing
- User submits a query
- Router retrieves relevant context from local vector DB
- Groq LLM determines if local context can answer (Yes/No)

### Step 3: Context Retrieval
- **If Yes**: Use context from local FAISS database
- **If No**: Invoke CrewAI web agents:
  - Search Agent: Finds relevant web pages
  - Scraping Agent: Extracts and summarizes content

### Step 4: Answer Generation
- Combines query + context
- Generates final answer using Groq Llama 3.1 model

## Dependencies

| Package | Purpose |
|---------|---------|
| langchain-groq | Groq LLM integration |
| faiss-cpu | Vector database |
| crewai | AI agent framework |
| crewai-tools | Agent tools (search, scrape) |
| google-search-results | Google search API |
| pypdf | PDF loading |
| python-dotenv | Environment variables |
| sentence-transformers | Text embeddings |
| langchain-community | LangChain integrations |
| langchain-huggingface | HuggingFace embeddings |

## Troubleshooting

### Common Issues

1. **API Key Errors**: Ensure all required keys are in `.env` file
2. **PDF Not Found**: Ensure `knowledge.pdf` exists in project directory
3. **Import Errors**: Verify all dependencies are installed (`pip install -r requirements.txt`)
4. **Memory Issues**: For large PDFs, consider reducing chunk size in `vector_db.py`

### Performance Tips

- For large PDFs, adjust `chunk_size` in `vector_db.py`
- Modify in `get_local `k` parameter_content()` to retrieve more/less context
- Adjust `max_tokens` in `answer_generator.py` for longer/shorter responses

## License

MIT License

