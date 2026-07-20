# 🧠 Complete Corrective RAG (CRAG) Learning Guide

> **A beginner-friendly walkthrough** — From "what is RAG?" to a fully agentic retrieval pipeline with structured output.  
> *Updated to use Google Gemini (free tier) for both embeddings and LLM.*

---

## 📑 Table of Contents

1. [Phase 1: Core Prerequisites](#phase-1-core-prerequisites)
   - [RAG — The Open Book Exam](#1-rag--retrieval-augmented-generation)
   - [Vector Databases — The Smart Filing Cabinet](#2-vector-databases)
   - [Agentic Routing & Grading — The Quality Control Agent](#3-agentic-routing--grading)
   - [Project File Tour](#project-file-tour)
2. [Phase 2: The Vector Filing Cabinet](#phase-2-the-vector-filing-cabinet)
3. [Phase 3: The Grader Agent](#phase-3-the-grader-agent-quality-control)
4. [Phase 4: The Fallback Loop](#phase-4-the-fallback-loop-self-correction)
5. [Phase 5: Structured Output with Pydantic](#phase-5-structured-output-with-pydantic)
6. [Full LangGraph Flow Diagram](#full-langgraph-flow-diagram)
7. [Running the Full Pipeline (Test Results)](#running-the-full-pipeline-test-results)
8. [Free Tier Quota Considerations](#free-tier-quota-considerations)
9. [Tech Stack & Dependencies](#tech-stack--dependencies)
10. [Quizzes (with Answers)](#quizzes-with-answers)
11. [Key Architecture Patterns](#quick-reference-key-architecture-patterns)
12. [Key Takeaways](#key-takeaways)

---

## Phase 1: Core Prerequisites

### 1️⃣ RAG — Retrieval-Augmented Generation

**Think of it like an "Open Book" exam.**

Normally, when you ask an AI (like ChatGPT) a question, it answers from memory — everything it learned during training. That's like a **closed book exam**. If the book had outdated info or just didn't cover your topic, the AI might guess and get it wrong (we call that a **hallucination**).

**RAG fixes this** by handing the AI an open book before the test. The system:

1. Takes your question
2. Searches a database for relevant documents (the "open book")
3. Hands the AI those documents + your question together
4. The AI reads the documents and answers *only from that material*

**Why it matters:** It grounds the AI in real, sourceable information instead of relying on memory. This is how you prevent hallucinations in production systems.

### 2️⃣ Vector Databases

**Think of a normal file cabinet vs. a smart one.**

A **regular search** (like Ctrl+F or Google keyword search) looks for exact word matches. If you search "feline" and your document says "cat", it won't find it.

A **vector database** is different. It stores each document as a **vector** — think of it as a list of numbers that represent the *meaning* of the text, not the exact words. When you search, it finds documents whose meaning is *closest* to your question's meaning.

**Analogy:** Imagine you file every document by its "vibe" or "essence" instead of its title. So "how do rockets work?" and "principles of space propulsion" would sit right next to each other in the filing cabinet because they're about the same *idea*, even though they use different words.

> **Google's `gemini-embedding-001`** outputs **768-dimensional vectors** (the list of numbers is 768 values long). OpenAI's `text-embedding-3-small` outputs 1,536-dimensional vectors. Different providers use different dimensions, but the concept is the same.

### 3️⃣ Agentic Routing & Grading

**Think of an assembly line inspector.**

In a basic RAG system, the retriever grabs documents, and the AI uses them blindly — even if the documents are completely irrelevant. That's like an assembly line that never checks if the parts are faulty.

**Agentic Grading** adds a **Quality Control (QC) agent** that:

1. Reads each retrieved document
2. Grades it: "Is this actually relevant to the user's question? Yes or No?"
3. **Filters out** irrelevant documents before the AI generates an answer
4. If *everything* is irrelevant, it triggers **self-correction** (rewrite the search, try again, or search the web)

This turns a dumb pipeline into an **intelligent agent** that can reflect on its own work and correct mistakes.

---

### Project File Tour

| File | Purpose |
|------|---------|
| `vector_filing_cabinet.py` | **Phase 2 standalone teaching script** — Loads sample docs, chunks them, stores in FAISS (local vector DB). Uses Google Gemini embedding model. |
| `corrective_rag.py` | **The full CRAG Application** — A Streamlit app with the complete agentic pipeline. Uses **Google Gemini** for BOTH embeddings AND the LLM (grader, generator, rewriter). Now supports **in-memory Qdrant** (no server needed!). |
| `test_crag_pipeline.py` | **✅ NEW** — Standalone test script. Runs the full CRAG pipeline (FAISS + Gemini + Pydantic) in the terminal without needing the Streamlit UI or Qdrant. |
| `requirements.txt` | All Python dependencies for the project |
| `knowledge.md` | The mentorship roadmap (the original teaching plan) |
| `README.md` | Basic setup and run instructions |
| `CRAG_LEARNING_GUIDE.md` | **This file** — Everything you've learned in one place |

> **Note:** Today we switched `corrective_rag.py` from OpenAI (embeddings) + Anthropic (Claude LLM) to **Google Gemini for everything** — saving you from paying for multiple API keys. Both files now use Google Gemini!

---

## Phase 2: The Vector Filing Cabinet

**File:** `vector_filing_cabinet.py`  
**Vector DB:** FAISS (local, no cloud needed)  
**Embeddings:** Google Gemini `models/gemini-embedding-001`

### The 5-Step Pipeline

#### Step 0: API Key Setup
```python
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    google_api_key = input("Paste your Google/Gemini API key: ")
    os.environ["GOOGLE_API_KEY"] = google_api_key
```

Checks environment variable first, then prompts interactively. Your key is never hardcoded in the file.

#### Step 1: Sample Documents
```python
sample_docs = [
    Document(page_content="""RAG is a technique that combines...""",
             metadata={"source": "rag_explained.txt", "topic": "RAG"}),
    # ... 4 more documents
]
```

Each `Document` has:
- **`page_content`** — the actual text
- **`metadata`** — tags like source filename and topic (essential for citations later)

The 5 sample topics: **AI**, **RAG**, **Vector Databases**, **Space**, **Chunking**

#### Step 2: Chunking — The Most Important Detail
```python
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=200,       # ~200 tokens per chunk
    chunk_overlap=50      # 50 tokens overlap between chunks
)
```

**Why chunking?** You can't stuff an entire textbook into a vector as one blob. You need to slice it into **bite-sized pieces**.

**Think of it like cutting a pizza:**
- Too big → Hard to handle, messy
- Too small → You lose the context (nobody wants a single pepperoni as a slice)
- **Overlap** (50 tokens) = The cheese that stretches between slices — it ensures no information falls through the cracks at the boundaries

**`RecursiveCharacterTextSplitter`** is smart about where it cuts — it tries paragraph breaks first (`\n\n`), then sentences (`.`), then words. Never cuts a sentence in half.

#### Step 3: Creating the Vector Filing Cabinet
```python
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)

vectorstore = FAISS.from_documents(documents=all_chunks, embedding=embeddings)
```

**The Magic:** Each chunk gets converted into a **vector** — a list of numbers representing the *semantic meaning* of the text. FAISS (Facebook AI Similarity Search) builds a super-fast lookup index.

**FAISS vs Qdrant:** 
- `vector_filing_cabinet.py` uses **FAISS** — local, no cloud service needed
- `corrective_rag.py` uses **Qdrant** — can run locally in-memory (no server!) or connect to a cloud instance

#### Step 4: Searching by Meaning
```python
results = vectorstore.similarity_search("What is RAG and how does it work?", k=2)
```

Even though no document uses the exact wording "What is RAG", the vector DB finds the one about RAG because it's about the **same meaning**.

#### Step 5: BONUS Interactive Mode
After the automated demo, you can type your own questions and see results in real-time.

### Key Takeaway
> **Vector DBs find meaning, not keywords.** This is the foundation of all RAG systems.

---

## Phase 3: The Grader Agent (Quality Control)

**The Problem:** The retriever grabs whatever is *closest* in vector space — but "closest" doesn't always mean "useful."

**The Solution:** An LLM-based Quality Control inspector.

### The `grade_documents()` Function

```python
def grade_documents(state):
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]
```

**Step 1:** Extract question and documents from the LangGraph state.

```python
    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=st.session_state.google_api_key,
        temperature=0, max_tokens=1000
    )
```

**Step 2:** **Google Gemini 2.5 Flash** is our "grader" — it understands meaning well enough to judge relevance. We chose it because:
- It's **free on Google's free tier** (no paid account needed)
- It handles structured JSON output well
- It's fast for simple grading tasks

```python
    prompt = PromptTemplate(template="""
You are grading the relevance of a retrieved document to a user question.
Return ONLY a JSON object with a "score" field that is either "yes" or "no".

Document: {context}
Question: {question}

Rules:
- Check for related keywords or semantic meaning
- Use lenient grading to only filter clear mismatches
- Return exactly like: {"score": "yes"} or {"score": "no"}
""")
```

**Key design decisions:**
1. **Strict JSON output** — `{"score": "yes"}` so we can parse it programmatically
2. **Lenient grading** — only filter out *clear* mismatches. Better to keep a slightly-off document than to toss a useful one
3. **No extra text** — instructs Gemini to return *nothing* but the JSON

```python
    filtered_docs = []
    search = "No"          # Flag: do we need web search?

    for d in documents:
        response = chain.invoke({"question": question, "context": d.page_content})
        # Parse JSON response
        json_match = re.search(r'\{.*\}', response)
        score = json.loads(json_match.group())

        if score.get("score") == "yes":
            filtered_docs.append(d)       # Keep it
        else:
            search = "Yes"                 # Mark for web search fallback

    return {"keys": {"documents": filtered_docs, "question": question, "run_web_search": search}}
```

**The return value contains:**
- `"No"` → All docs relevant → Skip to **generate**
- `"Yes"` → Some docs failed → **Transform query** and **search the web**

### Actual Test Result
In our live test with "What is RAG and how does it work?":
```
Doc #1 (rag_explained.txt): ✅ RELEVANT
Doc #2 (crag_overview.txt): ✅ RELEVANT
→ All docs good → proceeding to generate
```

---

## Phase 4: The Fallback Loop (Self-Correction)

**Why this exists:** In production, if the vector DB fails to find good docs, the system must **self-correct** — not fail silently.

### The 3 Functions

#### 1️⃣ `transform_query()` — The Rewriter

```python
def transform_query(state):
    prompt = PromptTemplate(template="""
Generate a search-optimized version of this question by
analyzing its core semantic meaning and intent.

{question}

Return only the improved question with no additional text:
""")
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
```

**Why rewrite?** The user's original question might be vague:
- User: *"How does it work?"* → Rewriter: *"How does the Corrective RAG retrieval pipeline work step by step?"*
- It turns a fuzzy question into a **search-engine-friendly** query

#### 2️⃣ `web_search()` — The Internet Fallback

```python
def web_search(state):
    tool = TavilySearchResults(api_key=tavily_api_key, max_results=3)
    search_results = execute_tavily_search(tool, question)

    web_document = Document(
        page_content="\n\n".join(web_results),
        metadata={"source": "tavily_search"}
    )
    documents.append(web_document)
```

**Why Tavily?** It's a search API built for AI agents — returns clean, parsed results instead of raw HTML. Has **1,000 free credits/month**. Also includes **retry logic** via `tenacity`:

```python
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def execute_tavily_search(tool, query):
    return tool.invoke({"query": query})
```

This retries up to 3 times with exponential backoff (4s, 8s, 10s).

#### 3️⃣ `decide_to_generate()` — The Router

```python
def decide_to_generate(state):
    search = state_dict["run_web_search"]

    if search == "Yes":
        return "transform_query"   # → rewrite → web search
    else:
        return "generate"          # → answer with what we have
```

This is the **decision point** that makes the system "agentic." It reads the flag set by the Grader and routes the flow accordingly.

### Why This Matters in Production

Without a fallback loop, a RAG system in a real company would:
- Silently give wrong answers when documents are missing
- Fail to handle questions outside the vector DB's knowledge
- Require manual retraining every time new info appears

**With self-correction:** The system always has an escape hatch — the web. It never just guesses.

---

## Phase 5: Structured Output with Pydantic

**The Missing Piece:** Before this phase, the system output free text. Now it outputs **strict JSON with citations**, enforced by Pydantic schemas.

### The Pydantic Models

```python
from pydantic import BaseModel, Field
from typing import List

class Source(BaseModel):
    """A single source citation with excerpt."""
    title: str = Field(description="Title or name of the source document")
    source: str = Field(description="Where this source came from (filename, URL, or 'tavily_search')")
    excerpt: str = Field(description="A short excerpt of relevant content (max 300 chars)")
    relevance: str = Field(description="How relevant: 'high', 'medium', or 'low'")

class FinalAnswer(BaseModel):
    """Structured final answer with source citations and confidence."""
    answer: str = Field(description="The comprehensive answer to the user's question")
    sources: List[Source] = Field(description="List of sources used to generate the answer")
    confidence: str = Field(description="'high' if grounded in docs, 'medium' if partial, 'low' if speculative")
```

**Why Pydantic?**
- Enforces a **contract** — the LLM *must* output this exact structure
- Provides **JSON schema** automatically via `get_format_instructions()`
- Validates at runtime — malformed output is caught before it reaches the user

### The Updated `generate()` Function

```python
def generate(state):
    parser = PydanticOutputParser(pydantic_object=FinalAnswer)

    prompt = PromptTemplate(
        template="""
Based on the following context, please answer the question.

Context (with sources):
{context}

Question:
{question}

{format_instructions}

Important rules:
- Base your answer ONLY on the provided context
- For each source you cite, include the exact source name and a brief excerpt
- Set confidence to "high"/"medium"/"low" based on how well the context supports the answer
""",
        input_variables=["context", "question"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    # Tag each document with its source metadata
    context = "\n\n---\n\n".join([
        f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
        for doc in documents
    ])

    # Chain: context+question → prompt → LLM → Pydantic parser
    rag_chain = (
        {"context": lambda x: context, "question": lambda x: question}
        | prompt
        | llm          # Uses ChatGoogleGenerativeAI (gemini-2.5-flash)
        | parser       # Returns a FinalAnswer object
    )

    structured_answer: FinalAnswer = rag_chain.invoke({})
    return {"keys": {
        "documents": documents,
        "question": question,
        "generation": structured_answer.model_dump_json(indent=2)
    }}
```

**The chain flow:**
```
Context + Question → Prompt Template → Gemini 2.5 Flash → PydanticOutputParser → FinalAnswer JSON
```

### Actual Test Output

Here's the real output from our test run:

```json
{
  "answer": "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation. It works by first retrieving relevant documents from a knowledge base. Instead of relying solely on the model's training data, RAG systems then use these retrieved documents to generate a more accurate and grounded response.",
  "sources": [
    {
      "title": "RAG Explained",
      "source": "rag_explained.txt",
      "excerpt": "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation. Instead of relying solely on the model's training data, RAG systems first retrieve relevant documents from a knowledge base, then use those documents to generate a more accurate and grounded response.",
      "relevance": "high"
    }
  ],
  "confidence": "high"
}
```

### Confidence Levels

| Confidence | Meaning | Display Color |
|------------|---------|---------------|
| `high` | Fully grounded in sources | ✅ Green (success) |
| `medium` | Partially grounded, some inference | ⚠️ Yellow (warning) |
| `low` | Insufficient context, answer limited | ❌ Red (error) |

### UI Display (Streamlit)

The structured output is displayed with:
1. **Color-coded confidence banner** at the top
2. **The answer** in markdown
3. **Expandable sources** — each with title, source path, relevance, and excerpt
4. **Raw JSON viewer** — expandable debug view using `st.json()`

---

## Full LangGraph Flow Diagram

```
                    ┌─────────────┐
                    │  User Input  │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   RETRIEVE   │  ← Fetch from Qdrant (or FAISS in test)
                    │  (documents) │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │    GRADE     │  ← QC Agent (Gemini 2.5 Flash)
                    │  relevant?   │
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │   DECIDE    │
                    └──┬──────┬───┘
                       │      │
              "No" ←──┘      └──→ "Yes" (some docs irrelevant)
                       │               │
                ┌──────▼──────┐  ┌─────▼──────────┐
                │  GENERATE    │  │ TRANSFORM QUERY │  ← Rewrite for better search
                │ (Gemini)     │  └─────┬──────────┘
                └──────┬──────┘        │
                       │          ┌─────▼──────────┐
                       │          │   WEB SEARCH    │  ← Tavily fallback
                       │          │  (the internet) │
                       │          └─────┬──────────┘
                       │                │
                ┌──────▼────────────────▼──────┐
                │         GENERATE               │
                │  (Structured Pydantic Output)  │
                └──────────────┬─────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  Final JSON Answer   │
                    │  (answer + sources   │
                    │   + confidence)      │
                    └─────────────────────┘
```

### State Machine Summary

| Node | What it does | LLM Used |
|------|-------------|----------|
| `retrieve` | Fetches documents from Qdrant vector DB | None |
| `grade_documents` | Judges relevance of each document | Gemini 2.5 Flash |
| `decide_to_generate` | Routes: generate OR transform+web search | None (logic only) |
| `transform_query` | Rewrites vague queries into search-optimized versions | Gemini 2.5 Flash |
| `web_search` | Searches the web via Tavily API | None |
| `generate` | Produces final structured JSON answer with citations | Gemini 2.5 Flash |

---

## Running the Full Pipeline (Test Results)

On **July 20, 2026**, we ran the full CRAG pipeline end-to-end with **Google Gemini** (free tier). Here are the results:

```
📂 PHASE 2: Building the Vector Filing Cabinet (FAISS)
  ✅ Created 4 sample documents
  ✂️ Chunked into 4 chunks (size=200, overlap=50)
  🧠 Building FAISS index with Google Gemini embeddings...
  ✅ FAISS index built successfully!

🔍 Searching for: "What is RAG and how does it work?"
  Result #1 (rag_explained.txt): RAG combines retrieval with generation...
  Result #2 (crag_overview.txt): CRAG adds self-correction...

🧪 PHASE 3: Grading Documents for Relevance
  Doc #1 (rag_explained.txt): ✅ RELEVANT
  Doc #2 (crag_overview.txt): ✅ RELEVANT
  ✅ All docs relevant → proceeding to generation

📋 PHASE 5: Generating Structured Answer (Pydantic)
  📊 Confidence: HIGH ✅
  📝 Answer: Retrieval-Augmented Generation (RAG) is a technique...
  📚 Sources: 1 (rag_explained.txt) with excerpt
```

**Every phase passed.** The test script is at `test_crag_pipeline.py` — run it anytime with:
```bash
GOOGLE_API_KEY='your-key' python test_crag_pipeline.py
```

---

## Free Tier Quota Considerations

Google Gemini's free tier has **daily and per-minute rate limits**. During testing, we hit quota issues with some models:

| Model | Status |
|-------|--------|
| `models/gemini-embedding-001` | ✅ **Works** (separate embedding quota, generous limits) |
| `models/gemini-2.0-flash` | ❌ Quota exhausted (daily limit) |
| `models/gemini-2.0-flash-lite` | ❌ Quota exhausted (same pool as 2.0 flash) |
| `models/gemini-2.5-flash` | ✅ **Works** (separate quota pool) |

**If you hit quota limits:** Wait for the daily reset or switch to a different Gemini model. The `-2.5-flash` model had separate quota from the `-2.0` models in our testing, so it's a good fallback.

### Qdrant: No Server Needed!

For local development, `corrective_rag.py` now supports **in-memory Qdrant mode**:

```python
if st.session_state.qdrant_url:
    client = QdrantClient(url=st.session_state.qdrant_url, api_key=...)
else:
    client = QdrantClient(":memory:")  # No server needed!
```

Just leave the Qdrant URL field empty in the sidebar, and it runs entirely in memory. For production, connect to Qdrant Cloud.

---

## Tech Stack & Dependencies

### Core Libraries

| Library | Purpose |
|---------|---------|
| `langchain` | RAG orchestration, document loaders, text splitters |
| `langgraph` | State machine workflow (graph-based pipeline) |
| `langchain-google-genai` | **Google Gemini** — both embeddings (`gemini-embedding-001`) AND LLM (`gemini-2.5-flash`) |
| `langchain-community` | Community integrations (Tavily, FAISS, Qdrant) |
| `qdrant-client` | Vector database client (local in-memory or cloud) |
| `faiss-cpu` | Local vector database (for `vector_filing_cabinet.py` and `test_crag_pipeline.py`) |
| `tavily-python` | Web search API (1,000 free credits/month) |
| `streamlit` | UI framework for the web app |
| `pydantic` | Structured output validation (Phase 5) |
| `tenacity` | Retry logic with exponential backoff |
| `tiktoken` | Token counting for text splitting |
| `nest-asyncio` | Async support in Streamlit |

### API Keys Needed

| Service | Where to Get It | Free? | Used For |
|---------|----------------|-------|----------|
| **Google Gemini** | [aistudio.google.com](https://aistudio.google.com/) | ✅ **Free tier available** | **Everything** — embeddings AND LLM (grader, generator, rewriter) |
| **Tavily** | [app.tavily.com](https://app.tavily.com/home) | ✅ **1,000 free credits/month** | Web search fallback (optional) |
| **Qdrant** | (None needed for local dev) | ✅ **Free** | In-memory mode needs no key. Cloud version optional. |

> **The big win:** With Google Gemini's free tier, you need **zero paid accounts** to run the full pipeline!

---

## Quizzes (with Answers)

### Quiz 1: Why do we need a Grader Agent?

**Question:** Which of these best describes **why** we need a Grader Agent in a RAG system?

- **A)** To make the code more complex and impressive-looking
- **B) ✅ To filter out irrelevant documents before generation so the AI doesn't hallucinate from bad context**
- **C)** To translate the user's question into multiple languages

**Why B is correct:** The retriever finds documents by vector similarity, not by actual usefulness. The Grader prevents the AI from reading irrelevant documents and hallucinating from bad context.

---

### Quiz 2: Symptom vs. History

**Question:** "What are the symptoms of the flu?"

**Retrieved docs:**
1. 📄 *"Influenza is a viral infection that causes fever, cough, and body aches..."*
2. 📄 *"The history of the influenza vaccine dates back to the 1940s..."*

**Answer: ✅ Only document 1** — Document 2 is about vaccine history, not symptoms.

---

### Quiz 3: What if all documents are relevant?

**Question:** In the LangGraph workflow, what happens if the Grader marks **all** retrieved documents as relevant?

- **A)** The system runs `transform_query` anyway, just to be safe
- **B) ✅ The system skips directly to `generate` and answers using those documents**
- **C)** The system does a web search anyway to double-check
- **D)** The system crashes

**Why B is correct:** When `run_web_search` is `"No"`, `decide_to_generate()` returns `"generate"` — the system routes directly to answer with the trusted documents.

---

## Quick Reference: Key Architecture Patterns

### 1. LangGraph State Flow
```python
workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_conditional_edges("grade_documents", decide_to_generate, {
    "transform_query": "transform_query",
    "generate": "generate",
})
```

### 2. The LLM-as-a-Judge Pattern (Grader)
```
Question + Document → Gemini 2.5 Flash → {"score": "yes"} or {"score": "no"}
```

### 3. Self-Correction (Fallback Loop)
```
Grade fails → Transform query → Web search (Tavily) → Generate with web results
```

### 4. Structured Output (Pydantic Contract)
```
LLM output → PydanticOutputParser(FinalAnswer) → Validated JSON → UI Display
```

### 5. Retry Pattern (Resilience)
```python
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def call_external_service():
    ...
```

### 6. In-Memory Vector DB (No Server Needed)
```python
client = QdrantClient(":memory:")  # Zero setup, zero cost
```

---

## Key Takeaways

1. **RAG = Open Book Exam** — Give the AI relevant documents to read before answering
2. **Vector DBs = Smart Filing Cabinets** — They store meaning, not keywords
3. **Grader Agent = Quality Control** — Filters out bad documents before generation
4. **Self-Correction = Safety Net** — When local docs fail, search the web
5. **Pydantic = Contract Enforcement** — Guarantees structured, auditable output
6. **LangGraph = State Machine** — Orchestrates the entire pipeline with conditional routing
7. **Google Gemini = Free Full Stack** — Both embeddings AND LLM from one free API key
8. **In-Memory Qdrant = Zero Setup** — Run the full pipeline without any server

---

> *"Good RAG is about resilience — not just finding answers, but knowing when to look elsewhere."*
