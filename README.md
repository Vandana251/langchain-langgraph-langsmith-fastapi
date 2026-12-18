# NexusSupport AI Workbench

A single-file **FastAPI** web application and interactive AI command dashboard built with **LangChain**, **LangGraph**, **LangSmith**, **HuggingFace Embeddings**, and **Google Gemini**.

---

## Features

- **Ask AI Chat (`/ask`):** Conversational assistant with LangGraph thread memory (`InMemorySaver`) and automatic tool calling for order lookups and policy checks.
- **LangGraph Conditional & HITL Workflow (`/support`, `/support/resume`):** Multi-branch `StateGraph` (`triage` → `lookup_shipment` / `fetch_guidelines` / `supervisor_gate` / `request_details` → `draft_reply`) with human-in-the-loop `interrupt` and `Command(resume=...)`.
- **Policy RAG (`/rag`):** Grounded Q&A over company guidelines indexed in `InMemoryVectorStore` using `sentence-transformers/all-MiniLM-L6-v2`.
- **Tool-Calling Agent (`/agent`):** Autonomous agent equipped with `fetch_shipment_record` and `query_company_guidelines` tools.
- **Structured Ticket Classifier (`/classify`):** Pydantic-validated `SupportClassification` (`intent`, `urgency`, `assigned_unit`).
- **LCEL Prompt Chain (`/chat`):** Configurable persona and tone pipeline (`prompt | llm | StrOutputParser`).
- **LangSmith Tracing & Evaluation (`/api/evaluate`):** `@traceable` instrumentation plus a 6-case triage accuracy benchmark in the dashboard.
- **Interactive Web Dashboard (`/`):** Single-page UI with dark/light theme, live KPIs, HITL approval queue, execution inspector, SVG + Mermaid workflow viewer, and live order registry editor.

---

## Project Structure

```text
Vandana LangChain_LangGraph_LangSmith/
├── Backend/
│   ├── main.py              # Single-file FastAPI backend + web dashboard UI
│   └── requirements.txt     # Python dependencies
├── Notebooks/
│   └── langchain_langgraph_langsmith_lab.ipynb
├── .gitignore
└── README.md
```

---

## Setup & Run (Windows PowerShell)

1. **Create and activate a virtual environment (if not already created):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r Backend\requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root or `Backend\.env` (never commit `.env` to Git):
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here

   # Optional: enable LangSmith cloud tracing
   LANGSMITH_TRACING=true
   LANGSMITH_PROJECT=support-assistant-lab
   LANGSMITH_API_KEY=your_langsmith_api_key_here
   ```

4. **Start the FastAPI server:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn main:app --app-dir Backend --reload
   ```

5. **Open in browser:**
   - Web Dashboard: http://127.0.0.1:8000/
   - Swagger API Docs: http://127.0.0.1:8000/docs

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Interactive NexusSupport AI Web Dashboard |
| `GET` | `/health` | Service health check |
| `GET` | `/graph` | Compiled LangGraph Mermaid diagram |
| `GET` | `/api/dashboard` | Live metrics, pending approvals, orders, and policies |
| `POST` | `/api/orders` | Add or update an order record |
| `POST` | `/api/evaluate` | Run the 6-case triage evaluation benchmark |
| `POST` | `/ask` | Conversational assistant with session memory |
| `POST` | `/chat` | Tone-controlled LCEL prompt chain |
| `POST` | `/classify` | Structured ticket classification |
| `POST` | `/rag` | Policy RAG Q&A with source chunks |
| `POST` | `/agent` | Tool-calling agent |
| `POST` | `/support` | LangGraph conditional workflow with HITL pause |
| `POST` | `/support/resume` | Resume a paused HITL workflow (`yes` / `no`) |
