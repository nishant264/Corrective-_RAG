from langchain import hub
from langchain.output_parsers import PydanticOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain.schema import Document
from pydantic import BaseModel, Field
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, WebBaseLoader
from langchain_community.tools import TavilySearchResults
from langchain_community.vectorstores import Qdrant
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langgraph.graph import END, StateGraph
from typing import Dict, TypedDict, List
from langchain_core.prompts import PromptTemplate
import pprint
import yaml
import nest_asyncio
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
import tempfile
import os
from tenacity import retry, stop_after_attempt, wait_exponential
import json


nest_asyncio.apply()

# ─────────────── PHASE 5: Structured Output Models ───────────────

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
    confidence: str = Field(description="Confidence level: 'high' if grounded in docs, 'medium' if partial, 'low' if speculative")


retriever = None

def initialize_session_state():
    """Initialize session state variables for API keys and URLs."""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
        # Initialize API keys and URLs
        st.session_state.google_api_key = os.getenv("GOOGLE_API_KEY", "")
        st.session_state.tavily_api_key = ""
        st.session_state.qdrant_api_key = ""
        st.session_state.qdrant_url = ""  # Leave empty for local in-memory mode
        st.session_state.doc_url = "https://arxiv.org/pdf/2307.09288.pdf"  
        
def setup_sidebar():
    """Setup sidebar for API keys and configuration."""
    with st.sidebar:
        st.subheader("API Configuration")
        st.session_state.google_api_key = st.text_input("Google Gemini API Key", value=st.session_state.google_api_key, type="password", help="Required for embeddings + LLM (Gemini Flash)")
        st.session_state.tavily_api_key = st.text_input("Tavily API Key (optional)", value=st.session_state.tavily_api_key, type="password")
        st.session_state.qdrant_url = st.text_input("Qdrant URL (leave empty for local in-memory)", value=st.session_state.qdrant_url, help="If empty, runs locally in memory (no server needed!)")
        st.session_state.qdrant_api_key = st.text_input("Qdrant API Key (optional)", value=st.session_state.qdrant_api_key, type="password")
        st.session_state.doc_url = st.text_input("Document URL", value=st.session_state.doc_url)
        
        if not st.session_state.google_api_key:
            st.warning("Please provide your Google Gemini API key")
            st.stop()
        
        st.session_state.initialized = True

initialize_session_state()
setup_sidebar()

# Use session state variables instead of config
google_api_key = st.session_state.google_api_key
tavily_api_key = st.session_state.tavily_api_key

# Lazy initialization — only create these when first needed
# (Prevents errors before user enters API key in sidebar)
embeddings = None
client = None

def get_embeddings():
    """Lazily create embeddings object once API key is set."""
    global embeddings
    if embeddings is None and st.session_state.google_api_key:
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=st.session_state.google_api_key
        )
    return embeddings

def get_client():
    """Lazily create Qdrant client (in-memory or remote)."""
    global client
    if client is None:
        if st.session_state.qdrant_url:
            client = QdrantClient(
                url=st.session_state.qdrant_url,
                api_key=st.session_state.qdrant_api_key
            )
        else:
            # In-memory mode — no server needed!
            client = QdrantClient(":memory:")
    return client

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
def execute_tavily_search(tool, query):
    return tool.invoke({"query": query})

def web_search(state):
    """Web search based on the re-phrased question using Tavily API."""
    print("~-web search-~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]
    
    # Create progress placeholder
    progress_placeholder = st.empty()
    progress_placeholder.info("Initiating web search...")
    
    try:
        # Validate Tavily API key
        if not st.session_state.tavily_api_key:
            progress_placeholder.warning("Tavily API key not provided - skipping web search")
            return {"keys": {"documents": documents, "question": question}}
        
        progress_placeholder.info("Configuring search tool...")
        
        # Initialize Tavily search tool
        tool = TavilySearchResults(
            api_key=st.session_state.tavily_api_key,
            max_results=3,
            search_depth="advanced"
        )
        
        # Execute search with retry logic
        progress_placeholder.info("Executing search query...")
        try:
            search_results = execute_tavily_search(tool, question)
        except Exception as search_error:
            progress_placeholder.error(f"Search failed after retries: {str(search_error)}")
            return {"keys": {"documents": documents, "question": question}}
        
        if not search_results:
            progress_placeholder.warning("No search results found")
            return {"keys": {"documents": documents, "question": question}}
        
        # Process results
        progress_placeholder.info("Processing search results...")
        web_results = []
        for result in search_results:
            # Extract and format relevant information
            content = (
                f"Title: {result.get('title', 'No title')}\n"
                f"Content: {result.get('content', 'No content')}\n"
            )
            web_results.append(content)
        
        # Create document from results
        web_document = Document(
            page_content="\n\n".join(web_results),
            metadata={
                "source": "tavily_search",
                "query": question,
                "result_count": len(web_results)
            }
        )
        documents.append(web_document)
        
        progress_placeholder.success(f"Successfully added {len(web_results)} search results")
        
    except Exception as error:
        error_msg = f"Web search error: {str(error)}"
        print(error_msg)
        progress_placeholder.error(error_msg)
    finally:
        progress_placeholder.empty()
    return {"keys": {"documents": documents, "question": question}}


def load_documents(file_or_url: str, is_url: bool = True) -> list:
    try:
        if is_url:
            loader = WebBaseLoader(file_or_url)
            loader.requests_per_second = 1
        else:
            file_extension = os.path.splitext(file_or_url)[1].lower()
            if file_extension == '.pdf':
                loader = PyPDFLoader(file_or_url)
            elif file_extension in ['.txt', '.md']:
                loader = TextLoader(file_or_url)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
        
        return loader.load()
    except Exception as e:
        st.error(f"Error loading document: {str(e)}")
        return []

st.subheader("Document Input")
input_option = st.radio("Choose input method:", ["URL", "File Upload"])

docs = None  

if input_option == "URL":
    url = st.text_input("Enter document URL:", value=st.session_state.doc_url)
    if url:
        docs = load_documents(url, is_url=True)
else:
    uploaded_file = st.file_uploader("Upload a document", type=['pdf', 'txt', 'md'])
    if uploaded_file:
        # Create a temporary file to store the upload
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            docs = load_documents(tmp_file.name, is_url=False)
        # Clean up the temporary file
        os.unlink(tmp_file.name)

if docs:
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=500, chunk_overlap=100
    )
    all_splits = text_splitter.split_documents(docs)

    client = get_client()
    collection_name = "rag-qdrant"

    try:
        # Try to delete the collection if it exists
        client.delete_collection(collection_name)
    except Exception:
        pass  

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=3072, distance=Distance.COSINE),
    )

    # Create vectorstore
    vectorstore = Qdrant(
        client=client,
        collection_name=collection_name,
        embeddings=get_embeddings(),
    )

    # Add documents to the vectorstore
    vectorstore.add_documents(all_splits)
    retriever = vectorstore.as_retriever()


class GraphState(TypedDict):
    keys: Dict[str, any]


def retrieve(state):
    print("~-retrieve-~")
    state_dict = state["keys"]
    question = state_dict["question"]
    
    if retriever is None:
        return {"keys": {"documents": [], "question": question}}
        
    documents = retriever.get_relevant_documents(question)
    return {"keys": {"documents": documents, "question": question}}


def generate(state):
    """Generate answer using Claude model with structured Pydantic output."""
    print("~-generate-~")
    state_dict = state["keys"]
    question, documents = state_dict["question"], state_dict["documents"]
    try:
        # Set up PydanticOutputParser to enforce structured JSON output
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
- Only set confidence to "high" if the context fully supports the answer
""",
            input_variables=["context", "question"],
            partial_variables={"format_instructions": parser.get_format_instructions()}
        )
        
        llm = ChatGoogleGenerativeAI(
            model="models/gemini-2.5-flash",
            google_api_key=st.session_state.google_api_key,
            temperature=0,
            max_tokens=2000
        )
        
        # Tag each document with its source metadata for citation tracking
        context = "\n\n---\n\n".join([
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
            for doc in documents
        ])

        # Create chain: context+question → prompt → LLM → Pydantic parser
        rag_chain = (
            {"context": lambda x: context, "question": lambda x: question} 
            | prompt 
            | llm 
            | parser  # PydanticOutputParser returns a FinalAnswer object
        )

        # Invoke chain — result is a FinalAnswer Pydantic object
        structured_answer: FinalAnswer = rag_chain.invoke({})
        
        return {
            "keys": {
                "documents": documents,
                "question": question,
                "generation": structured_answer.model_dump_json(indent=2)
            }
        }

    except Exception as e:
        error_msg = f"Error in generate function: {str(e)}"
        print(error_msg)
        st.error(error_msg)
        # Return a fallback structured answer on error
        fallback = FinalAnswer(
            answer=f"I encountered an error while generating the response: {str(e)}",
            sources=[],
            confidence="low"
        )
        return {
            "keys": {
                "documents": documents,
                "question": question,
                "generation": fallback.model_dump_json(indent=2)
            }
        }

def grade_documents(state):
    """Determines whether the retrieved documents are relevant."""
    print("~-check relevance-~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash", google_api_key=st.session_state.google_api_key,
                                 temperature=0, max_tokens=1000)

    prompt = PromptTemplate(template="""You are grading the relevance of a retrieved document to a user question.
        Return ONLY a JSON object with a "score" field that is either "yes" or "no".
        Do not include any other text or explanation.
        
        Document: {context}
        Question: {question}
        
        Rules:
        - Check for related keywords or semantic meaning
        - Use lenient grading to only filter clear mismatches
        - Return exactly like this example: {{"score": "yes"}} or {{"score": "no"}}""",
        input_variables=["context", "question"])

    chain = (
        prompt 
        | llm 
        | StrOutputParser()
    )

    filtered_docs = []
    search = "No"
    
    for d in documents:
        try:
            response = chain.invoke({"question": question, "context": d.page_content})
            import re
            json_match = re.search(r'\{.*\}', response)
            if json_match:
                response = json_match.group()
            
            import json
            score = json.loads(response)
            
            if score.get("score") == "yes":
                print("~-grade: document relevant-~")
                filtered_docs.append(d)
            else:
                print("~-grade: document not relevant-~")
                search = "Yes"
                
        except Exception as e:
            print(f"Error grading document: {str(e)}")
            # On error, keep the document to be safe
            filtered_docs.append(d)
            continue

    return {"keys": {"documents": filtered_docs, "question": question, "run_web_search": search}}


def transform_query(state):
    """Transform the query to produce a better question."""
    print("~-transform query-~")
    state_dict = state["keys"]
    question = state_dict["question"]
    documents = state_dict["documents"]

    # Create a prompt template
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
        max_tokens=1000
    )

    # Prompt
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})

    return {
        "keys": {"documents": documents, "question": better_question}
    }


def decide_to_generate(state):
    print("~-decide to generate-~")
    state_dict = state["keys"]
    search = state_dict["run_web_search"]

    if search == "Yes":
     
        print("~-decision: transform query and run web search-~")
        return "transform_query"
    else:
        print("~-decision: generate-~")
        return "generate"
    
def format_document(doc: Document) -> str:
    return f"""
    Source: {doc.metadata.get('source', 'Unknown')}
    Title: {doc.metadata.get('title', 'No title')}
    Content: {doc.page_content[:200]}...
    """

def format_state(state: dict) -> dict:
    formatted = {}
    
    for key, value in state.items():
        if key == "documents":
            formatted[key] = [format_document(doc) for doc in value]
        elif key == "generation" and isinstance(value, str):
            # Try to parse the JSON string for display
            try:
                formatted[key] = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                formatted[key] = value
        else:
            formatted[key] = value
            
    return formatted


workflow = StateGraph(GraphState)

# Define the nodes by langgraph
workflow.add_node("retrieve", retrieve) 
workflow.add_node("grade_documents", grade_documents)  
workflow.add_node("generate", generate) 
workflow.add_node("transform_query", transform_query)  
workflow.add_node("web_search", web_search) 

# Build graph
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    decide_to_generate,
    {
        "transform_query": "transform_query",
        "generate": "generate",
    },
)
workflow.add_edge("transform_query", "web_search")
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

st.title("🔄 Corrective RAG Agent")

st.text("A possible query: What are the experiment results and ablation studies in this research paper?")

# User input
user_question = st.text_input("Please enter your question:")

if user_question:
    inputs = {
        "keys": {
            "question": user_question,
        }
    }

    for output in app.stream(inputs):
        for key, value in output.items():
            with st.expander(f"Step '{key}':"):
                st.text(pprint.pformat(format_state(value["keys"]), indent=2, width=80))

    final_generation = value['keys'].get('generation', 'No final generation produced.')
    
    st.subheader("📋 Final Answer (Structured Output)")
    
    # Try to parse and display structured JSON
    try:
        parsed = json.loads(final_generation) if isinstance(final_generation, str) else final_generation
        
        # Display confidence with color coding
        confidence = parsed.get("confidence", "unknown")
        if confidence == "high":
            st.success(f"✅ Confidence: **{confidence.upper()}** — Answer is well-grounded in sources")
        elif confidence == "medium":
            st.warning(f"⚠️ Confidence: **{confidence.upper()}** — Partially grounded, some inference used")
        elif confidence == "low":
            st.error(f"❌ Confidence: **{confidence.upper()}** — Insufficient context, answer may be limited")
        else:
            st.info(f"Confidence: {confidence}")
        
        st.markdown("---")
        
        # Display the answer
        st.markdown("### Answer")
        st.markdown(parsed.get("answer", "No answer generated."))
        
        # Display sources
        sources = parsed.get("sources", [])
        if sources:
            st.markdown("---")
            st.markdown("### 📚 Sources")
            for i, source in enumerate(sources, 1):
                with st.expander(f"Source {i}: {source.get('title', 'Untitled')}"):
                    st.markdown(f"**Source:** `{source.get('source', 'Unknown')}`")
                    st.markdown(f"**Relevance:** {source.get('relevance', 'N/A')}")
                    st.markdown(f"**Excerpt:** _{source.get('excerpt', 'No excerpt')}_")
        
        # Show raw JSON as an expandable debug view
        with st.expander("🔧 Raw JSON Output"):
            st.json(parsed)
            
    except (json.JSONDecodeError, TypeError):
        # Fallback for non-JSON output
        st.write(final_generation)
