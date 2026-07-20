"""
🧪 CRAG Pipeline Test Script
=============================
Demonstrates the full Corrective RAG pipeline end-to-end:
  1. Load sample documents + chunk
  2. Create a local FAISS vector store (Google Gemini embeddings)
  3. Retrieve relevant docs for a question
  4. Grade documents for relevance (Gemini Flash)
  5. Generate structured answer with citations (Gemini Flash + Pydantic)

Run with:  python test_crag_pipeline.py
You'll be prompted for your Google Gemini API key if not in env var.
"""

import os
import json
import re
from typing import List

# ─────────────── Get API key ───────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    GOOGLE_API_KEY = input("Paste your Google/Gemini API key: ")


# ─────────────── Phase 2: Vector Filing Cabinet ───────────────
print("\n" + "=" * 70)
print("📂 PHASE 2: Building the Vector Filing Cabinet (FAISS)")
print("=" * 70)

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.schema import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
from langchain.output_parsers import PydanticOutputParser

# Create sample documents
docs = [
    Document(
        page_content="""Retrieval-Augmented Generation (RAG) is a technique that combines
        information retrieval with text generation. Instead of relying solely on the model's
        training data, RAG systems first retrieve relevant documents from a knowledge base,
        then use those documents to generate a more accurate and grounded response.""",
        metadata={"source": "rag_explained.txt", "topic": "RAG"}
    ),
    Document(
        page_content="""Vector databases store text as mathematical vectors - lists of numbers
        that represent the meaning of the text. When you search, the database finds vectors
        that are closest in distance to your query vector. This allows for semantic search
        rather than just keyword matching.""",
        metadata={"source": "vector_dbs.txt", "topic": "Vector Databases"}
    ),
    Document(
        page_content="""Chunking is the process of splitting large documents into smaller,
        manageable pieces before storing them in a vector database. Good chunking strategies
        balance between chunk size and overlap. Too large chunks contain too much noise;
        too small chunks lose context. Overlap ensures no information is lost at boundaries.""",
        metadata={"source": "chunking_guide.txt", "topic": "Chunking"}
    ),
    Document(
        page_content="""Corrective RAG (CRAG) adds a self-correction loop to standard RAG.
        After retrieving documents, a grader LLM checks relevance. If documents are irrelevant,
        the system rewrites the query and searches the web. This prevents hallucinations
        by ensuring the LLM only answers from verified, relevant context.""",
        metadata={"source": "crag_overview.txt", "topic": "CRAG"}
    ),
]

print(f"✅ Created {len(docs)} sample documents")

# Chunk the documents
text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=200, chunk_overlap=50
)
chunks = text_splitter.split_documents(docs)
print(f"✂️  Chunked into {len(chunks)} chunks (size=200, overlap=50)")

# Build FAISS vector store
print("🧠 Building FAISS index with Google Gemini embeddings...")
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=GOOGLE_API_KEY
)
vectorstore = FAISS.from_documents(documents=chunks, embedding=embeddings)
print("✅ FAISS index built successfully!")

# ─────────────── Phase 2: Search ───────────────
question = "What is RAG and how does it work?"
print(f"\n{'=' * 70}")
print(f"🔍 Searching for: \"{question}\"")
print("=" * 70)

retrieved = vectorstore.similarity_search(question, k=2)
for i, doc in enumerate(retrieved, 1):
    print(f"\n  Result #{i} (from {doc.metadata['source']}):")
    print(f"  {doc.page_content.strip()[:150]}...")

print(f"\n✅ Retrieved {len(retrieved)} documents for grading")

# ─────────────── Phase 3: Grader Agent ───────────────
print("\n" + "=" * 70)
print("🧪 PHASE 3: Grading Documents for Relevance")
print("=" * 70)

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
    max_tokens=1000
)

grade_prompt = PromptTemplate(
    template="""You are grading the relevance of a retrieved document to a user question.
Return ONLY a JSON object with a "score" field that is either "yes" or "no".

Document: {context}
Question: {question}

Rules:
- Check for related keywords or semantic meaning
- Use lenient grading to only filter clear mismatches
- Return exactly like: {{"score": "yes"}} or {{"score": "no"}}""",
    input_variables=["context", "question"]
)

grade_chain = grade_prompt | llm | StrOutputParser()

filtered_docs = []
needs_web_search = False

for i, doc in enumerate(retrieved, 1):
    response = grade_chain.invoke({"question": question, "context": doc.page_content})
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if json_match:
        score = json.loads(json_match.group())
        is_relevant = score.get("score") == "yes"
    else:
        is_relevant = True  # fallback: keep doc
    
    status = "✅ RELEVANT" if is_relevant else "❌ IRRELEVANT"
    print(f"  Doc #{i} ({doc.metadata['source']}): {status}")
    
    if is_relevant:
        filtered_docs.append(doc)
    else:
        needs_web_search = True

if needs_web_search:
    print(f"\n  ⚠️  Some docs failed → would trigger web search fallback")
else:
    print(f"\n  ✅ All docs relevant → proceeding directly to generation")

# ─────────────── Phase 5: Structured Output ───────────────
print("\n" + "=" * 70)
print("📋 PHASE 5: Generating Structured Answer (Pydantic)")
print("=" * 70)

# Pydantic models
class Source(BaseModel):
    title: str = Field(description="Title of the source document")
    source: str = Field(description="Where this source came from")
    excerpt: str = Field(description="Short excerpt (max 300 chars)")
    relevance: str = Field(description="'high', 'medium', or 'low'")

class FinalAnswer(BaseModel):
    answer: str = Field(description="The answer to the user's question")
    sources: List[Source] = Field(description="Sources used")
    confidence: str = Field(description="'high', 'medium', or 'low'")

parser = PydanticOutputParser(pydantic_object=FinalAnswer)

generate_prompt = PromptTemplate(
    template="""Based on the following context, please answer the question.

Context (with sources):
{context}

Question:
{question}

{format_instructions}

Important rules:
- Base your answer ONLY on the provided context
- For each source you cite, include the exact source name and a brief excerpt
- Set confidence to "high" if fully grounded, "medium" if partial, "low" if insufficient""",
    input_variables=["context", "question"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

generate_llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0,
    max_tokens=2000
)

# Tag each document with source metadata
context = "\n\n---\n\n".join([
    f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
    for doc in filtered_docs
])

rag_chain = (
    {"context": lambda x: context, "question": lambda x: question}
    | generate_prompt
    | generate_llm
    | parser
)

try:
    result: FinalAnswer = rag_chain.invoke({})
    
    # Display confidence with color indicator
    print(f"\n📊 Confidence: {result.confidence.upper()}")
    if result.confidence == "high":
        print("   Status: ✅ Well-grounded in sources")
    elif result.confidence == "medium":
        print("   Status: ⚠️  Partially grounded")
    else:
        print("   Status: ❌ Limited context")
    
    print(f"\n📝 Answer:\n{result.answer}")
    
    print(f"\n📚 Sources ({len(result.sources)}):")
    for i, src in enumerate(result.sources, 1):
        print(f"  {i}. {src.title}")
        print(f"     Source: {src.source}")
        print(f"     Relevance: {src.relevance}")
        print(f"     Excerpt: {src.excerpt[:100]}...")
    
    print(f"\n{'=' * 70}")
    print("🔧 Raw JSON Output:")
    print(result.model_dump_json(indent=2))
    print("=" * 70)
    
except Exception as e:
    print(f"\n❌ Error generating structured output: {e}")
    print("   Trying fallback: plain text generation...")
    
    # Fallback: plain generation
    fallback_prompt = PromptTemplate(
        template="Based on this context, answer the question.\n\nContext: {context}\n\nQuestion: {question}",
        input_variables=["context", "question"]
    )
    fallback_chain = fallback_prompt | generate_llm | StrOutputParser()
    fallback_answer = fallback_chain.invoke({"context": context, "question": question})
    print(f"\n📝 Answer: {fallback_answer}")

print("\n🎉 Done! The full CRAG pipeline works with Google Gemini!")
