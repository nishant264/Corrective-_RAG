"""
🔄 Corrective RAG — Agentic Retrieval-Augmented Generation Demo
================================================================
A polished Streamlit app demonstrating a self-correcting RAG pipeline
with document retrieval, relevance grading, query rewriting, web search
fallback, and structured Pydantic output.

Built for portfolio / recruiter demonstrations.
"""

import json
import os
import re
import tempfile
from typing import Any, Dict, List, Optional

import streamlit as st
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_community.tools import TavilySearchResults
from langchain_community.vectorstores import Qdrant
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field
from langchain.output_parsers import PydanticOutputParser
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from tenacity import retry, stop_after_attempt, wait_exponential
from typing import TypedDict

# ──────────────────────────────────────────────────────────────────────
# ASYNCIO PATCH  (required for WebBaseLoader inside Streamlit's event loop)
# ──────────────────────────────────────────────────────────────────────

import nest_asyncio
nest_asyncio.apply()

# ──────────────────────────────────────────────────────────────────────
# PAGE CONFIG (must be first Streamlit call)
# ──────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Corrective RAG — Agentic AI Pipeline",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────
# STYLES
# ──────────────────────────────────────────────────────────────────────

st.markdown(
    """
<style>
    /* ── Base styling ── */
    .main-header {
        font-size: 2.6rem !important;
        font-weight: 700 !important;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem !important;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-top: -0.3rem;
        margin-bottom: 1.5rem;
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
        border-bottom: 2px solid #334155;
        padding-bottom: 0.3rem;
    }

    /* ── Confidence badges ── */
    .badge-high {
        display: inline-block;
        background: #065f46;
        color: #6ee7b7;
        padding: 0.2rem 0.8rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: 1px solid #10b981;
    }
    .badge-medium {
        display: inline-block;
        background: #78350f;
        color: #fcd34d;
        padding: 0.2rem 0.8rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: 1px solid #f59e0b;
    }
    .badge-low {
        display: inline-block;
        background: #7f1d1d;
        color: #fca5a5;
        padding: 0.2rem 0.8rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: 1px solid #ef4444;
    }

    /* ── Pipeline steps ── */
    .pipeline-step {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.6rem 1rem;
        border-radius: 8px;
        margin-bottom: 0.4rem;
        background: #1e293b;
        border: 1px solid #334155;
        transition: all 0.2s ease;
    }
    .pipeline-step.active {
        background: #1e3a5f;
        border-color: #3b82f6;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.15);
    }
    .pipeline-step.done {
        background: #0f2e1a;
        border-color: #22c55e;
    }
    .pipeline-step .step-icon {
        font-size: 1.2rem;
        width: 28px;
        text-align: center;
    }
    .pipeline-step .step-label {
        font-weight: 500;
        font-size: 0.9rem;
    }
    .pipeline-step .step-desc {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-left: auto;
    }

    /* ── Source cards ── */
    .source-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.7rem;
        transition: all 0.15s ease;
    }
    .source-card:hover {
        border-color: #64748b;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }
    .source-card .source-title {
        font-weight: 600;
        font-size: 0.95rem;
    }
    .source-card .source-meta {
        font-size: 0.78rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
    .source-card .source-excerpt {
        font-size: 0.85rem;
        color: #cbd5e1;
        margin-top: 0.4rem;
        padding: 0.5rem;
        background: #0f172a;
        border-radius: 6px;
        font-style: italic;
        border-left: 3px solid #3b82f6;
    }

    /* ── Document stats card ── */
    .stat-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
    }
    .stat-card .stat-number {
        font-size: 1.6rem;
        font-weight: 700;
        color: #60a5fa;
    }
    .stat-card .stat-label {
        font-size: 0.75rem;
        color: #94a3b8;
        margin-top: -0.2rem;
    }

    /* ── Architecture flow ── */
    .flow-container {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: center;
        gap: 0.3rem;
        padding: 0.8rem 0;
    }
    .flow-node {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.5rem 1rem;
        font-size: 0.8rem;
        font-weight: 500;
        text-align: center;
        min-width: 80px;
        transition: all 0.15s ease;
    }
    .flow-node:hover {
        border-color: #60a5fa;
        background: #1e3a5f;
    }
    .flow-node.retrieve { border-color: #3b82f6; }
    .flow-node.grade { border-color: #f59e0b; }
    .flow-node.transform { border-color: #8b5cf6; }
    .flow-node.search { border-color: #06b6d4; }
    .flow-node.generate { border-color: #22c55e; }
    .flow-arrow {
        color: #475569;
        font-size: 1.2rem;
        padding: 0 0.2rem;
    }
    .flow-label {
        font-size: 0.65rem;
        color: #64748b;
        text-align: center;
    }

    /* ── Metric tiles for architecture stats ── */
    .arch-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
        gap: 0.6rem;
        margin: 0.8rem 0;
    }
    .arch-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.7rem 0.9rem;
        text-align: center;
    }
    .arch-card .arch-icon { font-size: 1.5rem; }
    .arch-card .arch-title { font-size: 0.75rem; color: #94a3b8; margin-top: 0.1rem; }
    .arch-card .arch-desc { font-size: 0.65rem; color: #64748b; margin-top: 0.1rem; }

    /* ── Misc ── */
    .stTextInput input, .stTextArea textarea {
        background-color: #1e293b !important;
        color: #f1f5f9 !important;
        border-color: #334155 !important;
    }
    .stButton button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.15s ease;
    }
    .stButton button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25);
    }
    hr { border-color: #334155 !important; }

    @media (prefers-color-scheme: light) {
        .pipeline-step { background: #f8fafc; border-color: #e2e8f0; }
        .pipeline-step.active { background: #eff6ff; border-color: #3b82f6; }
        .pipeline-step.done { background: #f0fdf4; border-color: #22c55e; }
        .source-card { background: #f8fafc; border-color: #e2e8f0; }
        .source-card .source-excerpt { background: #f1f5f9; color: #334155; }
        .stat-card { background: #f8fafc; border-color: #e2e8f0; }
        .flow-node { background: #f8fafc; border-color: #e2e8f0; }
        .flow-node:hover { background: #eff6ff; border-color: #3b82f6; }
        .arch-card { background: #f8fafc; border-color: #e2e8f0; }
        .section-title { border-bottom-color: #e2e8f0; }
        .pipeline-step .step-desc { color: #64748b; }
        hr { border-color: #e2e8f0 !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)

# ──────────────────────────────────────────────────────────────────────
# DATA MODELS  (Phase 5)
# ──────────────────────────────────────────────────────────────────────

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
    confidence: str = Field(
        description="Confidence level: 'high' if grounded in docs, 'medium' if partial, 'low' if speculative"
    )


# ──────────────────────────────────────────────────────────────────────
# LANGGRAPH STATE
# ──────────────────────────────────────────────────────────────────────

class GraphState(TypedDict):
    keys: Dict[str, Any]


# ──────────────────────────────────────────────────────────────────────
# PIPELINE NODES  (Phases 2-5)
# ──────────────────────────────────────────────────────────────────────

def retrieve(state):
    """Node: retrieve documents from Qdrant vector store."""
    print("~~ retrieve ~~")
    state_dict = state["keys"]
    question = state_dict["question"]

    if st.session_state.get("retriever") is None:
        return {"keys": {"documents": [], "question": question}}

    documents = st.session_state["retriever"].get_relevant_documents(question)
    return {"keys": {"documents": documents, "question": question}}


def grade_documents(state):
    """Node: LLM-as-judge — grades each retrieved document for relevance."""
    print("~~ grade_documents ~~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=st.session_state.google_api_key,
        temperature=0,
        max_tokens=1000,
    )

    prompt = PromptTemplate(
        template="""You are grading the relevance of a retrieved document to a user question.
Return ONLY a JSON object with a "score" field that is either "yes" or "no".
Do not include any other text or explanation.

Document: {context}
Question: {question}

Rules:
- Check for related keywords or semantic meaning
- Use lenient grading to only filter clear mismatches
- Return exactly like this: {{"score": "yes"}} or {{"score": "no"}}""",
        input_variables=["context", "question"],
    )

    chain = prompt | llm | StrOutputParser()

    filtered_docs = []
    search = "No"

    for d in documents:
        try:
            response = chain.invoke({"question": question, "context": d.page_content})
            json_match = re.search(r"\{.*\}", response)
            if json_match:
                response = json_match.group()
            score = json.loads(response)
            if score.get("score") == "yes":
                filtered_docs.append(d)
            else:
                search = "Yes"
        except Exception:
            filtered_docs.append(d)

    return {
        "keys": {
            "documents": filtered_docs,
            "question": question,
            "run_web_search": search,
        }
    }


def transform_query(state):
    """Node: rewrite a vague query into a search-optimized version."""
    print("~~ transform_query ~~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    prompt = PromptTemplate(
        template="""Generate a search-optimized version of this question by
analyzing its core semantic meaning and intent.
\n ------- \n
{question}
\n ------- \n
Return only the improved question with no additional text:""",
        input_variables=["question"],
    )

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=st.session_state.google_api_key,
        temperature=0,
        max_tokens=1000,
    )

    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
    return {"keys": {"documents": documents, "question": better_question}}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def _execute_tavily(tool, query):
    return tool.invoke({"query": query})


def web_search(state):
    """Node: Tavily web search fallback when documents are irrelevant."""
    print("~~ web_search ~~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    if not st.session_state.get("tavily_api_key"):
        return {"keys": {"documents": documents, "question": question}}

    try:
        tool = TavilySearchResults(
            api_key=st.session_state.tavily_api_key,
            max_results=3,
            search_depth="advanced",
        )
        search_results = _execute_tavily(tool, question)
        if search_results:
            web_results = []
            for result in search_results:
                content = (
                    f"Title: {result.get('title', 'No title')}\n"
                    f"Content: {result.get('content', 'No content')}\n"
                )
                web_results.append(content)
            web_doc = Document(
                page_content="\n\n".join(web_results),
                metadata={
                    "source": "tavily_search",
                    "query": question,
                    "result_count": len(web_results),
                },
            )
            documents.append(web_doc)
    except Exception as e:
        print(f"Web search error: {e}")

    return {"keys": {"documents": documents, "question": question}}


def generate(state):
    """Node: generate the final structured answer with Pydantic enforcement."""
    print("~~ generate ~~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    parser = PydanticOutputParser(pydantic_object=FinalAnswer)

    prompt = PromptTemplate(
        template="""Based on the following context, please answer the question.

Context (with sources):
{context}

Question:
{question}

{format_instructions}

Important rules:
- Base your answer ONLY on the provided context — do not use prior knowledge
- For each source you cite, include the exact source name and a brief excerpt
- If the context is insufficient to fully answer, set confidence to "low" and explain what's missing
- If partially answerable from context, set confidence to "medium"
- Only set confidence to "high" if the context fully supports the answer""",
        input_variables=["context", "question"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=st.session_state.google_api_key,
        temperature=0,
        max_tokens=2000,
    )

    context = "\n\n---\n\n".join(
        [
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
            for doc in documents
        ]
    )

    rag_chain = (
        {"context": lambda x: context, "question": lambda x: question}
        | prompt
        | llm
        | parser
    )

    try:
        structured_answer: FinalAnswer = rag_chain.invoke({})
        return {
            "keys": {
                "documents": documents,
                "question": question,
                "generation": structured_answer.model_dump_json(indent=2),
            }
        }
    except Exception as e:
        fallback = FinalAnswer(
            answer=f"I encountered an error while generating the response: {str(e)}",
            sources=[],
            confidence="low",
        )
        return {
            "keys": {
                "documents": documents,
                "question": question,
                "generation": fallback.model_dump_json(indent=2),
            }
        }


def decide_to_generate(state):
    """Edge: route to transform+web-search or straight to generation."""
    search = state["keys"]["run_web_search"]
    if search == "Yes":
        return "transform_query"
    return "generate"


# ──────────────────────────────────────────────────────────────────────
# BUILD LANGGRAPH
# ──────────────────────────────────────────────────────────────────────

def build_graph():
    """Construct and compile the CRAG StateGraph."""
    workflow = StateGraph(GraphState)

    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)
    workflow.add_node("web_search", web_search)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {"transform_query": "transform_query", "generate": "generate"},
    )
    workflow.add_edge("transform_query", "web_search")
    workflow.add_edge("web_search", "generate")
    workflow.add_edge("generate", END)

    return workflow.compile()


# ──────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────

def load_document(file_or_url: str, is_url: bool = True) -> List[Document]:
    """Load a document from a URL or local file path."""
    try:
        if is_url:
            loader = WebBaseLoader(file_or_url)
            loader.requests_per_second = 1
        else:
            ext = os.path.splitext(file_or_url)[1].lower()
            if ext == ".pdf":
                loader = PyPDFLoader(file_or_url)
            elif ext in (".txt", ".md"):
                loader = TextLoader(file_or_url)
            else:
                st.error(f"Unsupported file type: {ext}")
                return []
        return loader.load()
    except Exception as e:
        st.error(f"Error loading document: {e}")
        return []


def index_document(docs: List[Document]) -> bool:
    """Chunk, embed, and index documents into Qdrant. Returns True on success."""
    if not docs:
        return False

    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=100
    )
    chunks = text_splitter.split_documents(docs)

    try:
        # Store chunks for display
        st.session_state["indexed_chunks"] = chunks
        st.session_state["indexed_docs"] = docs

        client = QdrantClient(":memory:")
        collection_name = "rag-demo"

        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE),
        )

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=st.session_state.google_api_key,
        )

        vectorstore = Qdrant(
            client=client,
            collection_name=collection_name,
            embeddings=embeddings,
        )
        vectorstore.add_documents(chunks)

        st.session_state["retriever"] = vectorstore.as_retriever()
        st.session_state["vectorstore_ready"] = True
        return True

    except Exception as e:
        st.error(f"Indexing failed: {e}")
        st.session_state["vectorstore_ready"] = False
        return False


def render_confidence_badge(confidence: str) -> str:
    """Return an HTML badge for confidence level."""
    mapping = {
        "high": ("badge-high", "HIGH"),
        "medium": ("badge-medium", "MEDIUM"),
        "low": ("badge-low", "LOW"),
    }
    cls, label = mapping.get(confidence.lower(), ("badge-low", "UNKNOWN"))
    return f'<span class="{cls}">{label}</span>'


def render_pipeline_step(step_id: str, label: str, desc: str, status: str):
    """Render a single step in the pipeline progress view."""
    icon_map = {
        "waiting": "⏳",
        "active": "⚡",
        "done": "✅",
        "error": "❌",
    }
    icon = icon_map.get(status, "⏳")
    cls = f"pipeline-step {status}"
    return f"""
    <div class="{cls}">
        <span class="step-icon">{icon}</span>
        <span class="step-label">{label}</span>
        <span class="step-desc">{desc}</span>
    </div>
    """


# ──────────────────────────────────────────────────────────────────────
# SESSION STATE INIT
# ──────────────────────────────────────────────────────────────────────

if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.google_api_key = os.getenv("GOOGLE_API_KEY", "")
    st.session_state.tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    st.session_state.vectorstore_ready = False
    st.session_state.retriever = None
    st.session_state.indexed_chunks = []
    st.session_state.indexed_docs = []
    st.session_state.last_answer = None
    st.session_state.pipeline_running = False

# ──────────────────────────────────────────────────────────────────────
# UI — SIDEBAR
# ──────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    with st.expander("🔑 API Keys", expanded=not st.session_state.google_api_key):
        st.session_state.google_api_key = st.text_input(
            "Google Gemini API Key",
            value=st.session_state.google_api_key,
            type="password",
            help="Required: Used for embeddings + LLM (Gemini Flash). Get one free at aistudio.google.com",
            placeholder="AIzaSy...",
        )
        st.session_state.tavily_api_key = st.text_input(
            "Tavily API Key (optional)",
            value=st.session_state.tavily_api_key,
            type="password",
            help="Optional: Used for web search fallback. Get 1K free credits at tavily.com",
            placeholder="tvly-...",
        )

    st.divider()
    st.markdown("### 📄 Document Source")

    input_method = st.radio(
        "Choose input:",
        ["🔗 URL", "📁 File Upload"],
        horizontal=True,
        label_visibility="collapsed",
    )

    doc_url = st.text_input(
        "Document URL",
        value="https://arxiv.org/pdf/2307.09288.pdf",
        help="Paste a URL to a PDF, text file, or webpage",
        disabled=(input_method != "🔗 URL"),
    )

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt", "md"],
        disabled=(input_method != "📁 File Upload"),
        label_visibility="collapsed",
    )

    index_button = st.button(
        "🚀 Index Document",
        type="primary",
        use_container_width=True,
        disabled=not st.session_state.google_api_key,
    )

    if index_button:
        if input_method == "🔗 URL" and doc_url:
            with st.spinner("Loading document..."):
                docs = load_document(doc_url, is_url=True)
                if index_document(docs):
                    st.success(f"✅ Indexed {len(docs)} page(s)")
                    st.rerun()
        elif input_method == "📁 File Upload" and uploaded_file:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=os.path.splitext(uploaded_file.name)[1]
                ) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                with st.spinner("Loading document..."):
                    docs = load_document(tmp_path, is_url=False)
                    if index_document(docs):
                        st.success(f"✅ Indexed {len(docs)} page(s)")
                        st.rerun()
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        else:
            st.warning("Please provide a document URL or upload a file.")

    # ── Stats ──
    if st.session_state.vectorstore_ready:
        st.divider()
        st.markdown("### 📊 Index Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f'<div class="stat-card"><div class="stat-number">{len(st.session_state.indexed_docs)}</div><div class="stat-label">Documents</div></div>',
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                f'<div class="stat-card"><div class="stat-number">{len(st.session_state.indexed_chunks)}</div><div class="stat-label">Chunks</div></div>',
                unsafe_allow_html=True,
            )

    # ── Example questions ──
    st.divider()
    st.markdown("### 💡 Examples")
    st.caption("Click to auto-fill a question:")
    if st.button("Show experiment results", use_container_width=True, help="Ask about the paper's findings"):
        st.session_state["suggested_question"] = "What are the experiment results and ablation studies in this research paper?"
        st.rerun()
    if st.button("Explain the methodology", use_container_width=True):
        st.session_state["suggested_question"] = "What methodology does this paper propose?"
        st.rerun()
    if st.button("What is Corrective RAG?", use_container_width=True):
        st.session_state["suggested_question"] = "What is Corrective RAG and how does it differ from standard RAG?"
        st.rerun()

# ──────────────────────────────────────────────────────────────────────
# UI — MAIN AREA
# ──────────────────────────────────────────────────────────────────────

# ── Header ──
col1, col2 = st.columns([8, 2])
with col1:
    st.markdown('<div class="main-header">🔄 Corrective RAG</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">An agentic, self-correcting Retrieval-Augmented Generation pipeline '
        "— with relevance grading, query rewriting, web search fallback, & structured output.</div>",
        unsafe_allow_html=True,
    )
with col2:
    st.markdown("### Status", unsafe_allow_html=True)
    status_dot = "🟢" if st.session_state.vectorstore_ready else "🔴"
    status_text = "Ready" if st.session_state.vectorstore_ready else "No Index"
    st.markdown(f"<div style='text-align:center;font-size:0.9rem;'>{status_dot} {status_text}</div>", unsafe_allow_html=True)

# ── Architecture diagram (always visible) ──
with st.expander("🏗️ Pipeline Architecture", expanded=False):
    st.markdown(
        """
    <div class="flow-container">
        <div><div class="flow-node retrieve">📥 Retrieve</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node grade">🧪 Grade</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node generate">✍️ Generate</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node" style="border-color:#3b82f6;">✅ Answer</div></div>
    </div>
    <div style="text-align:center;margin-top:-0.3rem;">
        <span class="flow-label">Grade passes → generate directly</span>
    </div>
    <div style="border-top:1px dashed #334155;margin:0.6rem 0;"></div>
    <div class="flow-container">
        <div><div class="flow-node grade">🧪 Grade</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node transform">✏️ Rewrite</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node search">🌐 Web Search</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node generate">✍️ Generate</div></div>
        <span class="flow-arrow">→</span>
        <div><div class="flow-node" style="border-color:#3b82f6;">✅ Answer</div></div>
    </div>
    <div style="text-align:center;margin-top:-0.3rem;">
        <span class="flow-label">Grade fails → rewrite query & web search fallback</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Architecture highlights
    st.markdown(
        """
    <div class="arch-grid">
        <div class="arch-card">
            <div class="arch-icon">📥</div>
            <div class="arch-title">Vector Retrieval</div>
            <div class="arch-desc">Qdrant in-memory + Gemini embeddings</div>
        </div>
        <div class="arch-card">
            <div class="arch-icon">🧪</div>
            <div class="arch-title">LLM Grading</div>
            <div class="arch-desc">Gemini Flash judges relevance per doc</div>
        </div>
        <div class="arch-card">
            <div class="arch-icon">✏️</div>
            <div class="arch-title">Query Rewriting</div>
            <div class="arch-desc">Auto-improves vague queries</div>
        </div>
        <div class="arch-card">
            <div class="arch-icon">🌐</div>
            <div class="arch-title">Web Search</div>
            <div class="arch-desc">Tavily API fallback when docs are poor</div>
        </div>
        <div class="arch-card">
            <div class="arch-icon">📋</div>
            <div class="arch-title">Structured Output</div>
            <div class="arch-desc">Pydantic-enforced JSON + citations</div>
        </div>
        <div class="arch-card">
            <div class="arch-icon">🔄</div>
            <div class="arch-title">LangGraph</div>
            <div class="arch-desc">State machine orchestrates the flow</div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

# ── Question input ──
st.markdown("---")
st.markdown("### 💬 Ask a Question")

default_question = st.session_state.pop("suggested_question", "")
question = st.text_input(
    "Enter your question about the indexed document:",
    value=default_question,
    placeholder="e.g., What are the experiment results in this paper?",
    label_visibility="collapsed",
)

run_pipeline = st.button(
    "▶️ Run Pipeline",
    type="primary",
    use_container_width=True,
    disabled=not (question and st.session_state.vectorstore_ready),
)

# ──────────────────────────────────────────────────────────────────────
# EXECUTE PIPELINE
# ──────────────────────────────────────────────────────────────────────

if run_pipeline and question and st.session_state.vectorstore_ready:
    st.session_state.pipeline_running = True
    st.session_state.last_answer = None

    pipeline_placeholder = st.empty()
    steps_status = {
        "retrieve": "waiting",
        "grade_documents": "waiting",
        "transform_query": "waiting",
        "web_search": "waiting",
        "generate": "waiting",
    }

    step_labels = {
        "retrieve": "📥 Retrieve",
        "grade_documents": "🧪 Grade Documents",
        "transform_query": "✏️ Rewrite Query",
        "web_search": "🌐 Web Search",
        "generate": "✍️ Generate Answer",
    }

    step_descs = {
        "retrieve": "Fetching relevant documents from vector DB",
        "grade_documents": "LLM judges relevance of each document",
        "transform_query": "Rewriting query for better search results",
        "web_search": "Searching the web for additional context",
        "generate": "LLM produces structured answer with citations",
    }

    def _render_steps(steps_status):
        html = '<div style="margin:1rem 0;">'
        for step_id in ["retrieve", "grade_documents", "transform_query", "web_search", "generate"]:
            html += render_pipeline_step(
                step_id,
                step_labels[step_id],
                step_descs[step_id],
                steps_status[step_id],
            )
        html += "</div>"
        return html

    pipeline_placeholder.markdown(
        _render_steps(steps_status), unsafe_allow_html=True
    )

    # Run pipeline step by step
    graph = build_graph()
    inputs = {"keys": {"question": question}}

    try:
        final_output = None
        for output in graph.stream(inputs):
            final_output = output
            for key, value in output.items():
                if key in steps_status:
                    steps_status[key] = "done"
                pipeline_placeholder.markdown(
                    _render_steps(steps_status), unsafe_allow_html=True
                )

        # Extract final generation from the last output
        final_generation = None
        if final_output:
            for val in final_output.values():
                if isinstance(val, dict) and "keys" in val:
                    gen = val["keys"].get("generation")
                    if gen:
                        final_generation = gen
                        break
            # Also check top-level keys
            if not final_generation and "keys" in final_output:
                final_generation = final_output["keys"].get("generation")

        st.session_state.last_answer = final_generation
    finally:
        st.session_state.pipeline_running = False

# ──────────────────────────────────────────────────────────────────────
# DISPLAY RESULTS
# ──────────────────────────────────────────────────────────────────────

last = st.session_state.get("last_answer")
if last:
    st.markdown("---")
    st.markdown("### 📋 Final Answer")

    try:
        parsed = json.loads(last) if isinstance(last, str) else last

        # ── Confidence badge ──
        confidence = parsed.get("confidence", "low")
        badge_html = render_confidence_badge(confidence)
        conf_msgs = {
            "high": "✅ Well-grounded in the provided sources",
            "medium": "⚠️ Partially supported; some inferences made",
            "low": "❌ Limited context; answer may be incomplete",
        }
        conf_msg = conf_msgs.get(confidence.lower(), "")
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:0.8rem;margin-bottom:0.8rem;">'
            f'<div>{badge_html}</div>'
            f'<div style="font-size:0.85rem;color:#94a3b8;">{conf_msg}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # ── Answer ──
        st.markdown("#### Answer")
        st.markdown(parsed.get("answer", "No answer generated."))

        # ── Sources ──
        sources = parsed.get("sources", [])
        if sources:
            st.markdown("#### 📚 Sources")
            for i, src in enumerate(sources, 1):
                excerpt = src.get("excerpt", "No excerpt")
                if len(excerpt) > 300:
                    excerpt = excerpt[:300] + "…"
                st.markdown(
                    f"""
                <div class="source-card">
                    <div class="source-title">📄 {i}. {src.get('title', 'Untitled')}</div>
                    <div class="source-meta">
                        Source: <code>{src.get('source', 'Unknown')}</code>
                        &nbsp;·&nbsp; Relevance: <strong>{src.get('relevance', 'N/A')}</strong>
                    </div>
                    <div class="source-excerpt">“{excerpt}”</div>
                </div>
                """,
                    unsafe_allow_html=True,
                )

        # ── Raw JSON debug ──
        with st.expander("🔧 Raw JSON Output"):
            st.json(parsed)

    except (json.JSONDecodeError, TypeError) as e:
        st.warning(f"Could not parse structured output: {e}")
        st.code(last, language="json")

elif not run_pipeline and not st.session_state.pipeline_running:
    st.info("👆 Index a document first, then ask a question to see the CRAG pipeline in action.")

# ── Footer ──
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#64748b;font-size:0.75rem;'>"
    "Built with LangGraph · Qdrant · Gemini Flash · Streamlit · Pydantic · "
    "<a href='https://github.com/langchain-ai/langgraph' style='color:#60a5fa;' target='_blank'>LangGraph</a>"
    "</div>",
    unsafe_allow_html=True,
)
