"""
📦 PHASE 2: The Vector Filing Cabinet
=======================================
A standalone teaching script that demonstrates:
  1. Loading sample documents
  2. Chunking (slicing documents into pieces)
  3. Embedding (turning text into numbers/vectors)
  4. Storing in a local vector database (FAISS)
  5. Searching by meaning

No cloud services needed! FAISS runs entirely on your machine.
You just need your Google/Gemini API key for embeddings.
"""

import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.schema import Document

# ─────────────── STEP 0: Set your API key ───────────────
# You'll need this for embeddings (turning text into vectors)
# Using Google Gemini's embedding model instead of OpenAI
google_api_key = os.getenv("GOOGLE_API_KEY")
if not google_api_key:
    google_api_key = input("Paste your Google/Gemini API key: ")
    os.environ["GOOGLE_API_KEY"] = google_api_key

# ─────────────── STEP 1: Create some sample documents ───────────────
# In a real app, these would be loaded from files or URLs.
# Here we'll use some sample texts about AI and space.

print("=" * 60)
print("📂 STEP 1: Creating sample documents")
print("=" * 60)

sample_docs = [
    Document(
        page_content="""Artificial intelligence is transforming the way we build software.
        Large Language Models like GPT-4 and Claude can understand and generate human-like text.
        These models are trained on massive amounts of text data from the internet.""",
        metadata={"source": "ai_intro.txt", "topic": "AI"}
    ),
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
        page_content="""The Solar System consists of the Sun and eight planets: Mercury, Venus,
        Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. Earth is the third planet from the
        Sun and the only known planet to support life. Mars has been a primary target for
        space exploration due to its potential for past microbial life.""",
        metadata={"source": "solar_system.txt", "topic": "Space"}
    ),
    Document(
        page_content="""Chunking is the process of splitting large documents into smaller,
        manageable pieces before storing them in a vector database. Good chunking strategies
        balance between chunk size and overlap. Too large chunks contain too much noise;
        too small chunks lose context. Overlap ensures no information is lost at boundaries.""",
        metadata={"source": "chunking_guide.txt", "topic": "Chunking"}
    ),
]

print(f"✅ Created {len(sample_docs)} sample documents")
for doc in sample_docs:
    print(f"   📄 {doc.metadata['source']:25s} | Topic: {doc.metadata['topic']}")

# ─────────────── STEP 2: Chunk the documents ───────────────

print("\n" + "=" * 60)
print("✂️  STEP 2: Chunking the documents")
print("=" * 60)

text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=200,       # Smaller chunk size for demo purposes
    chunk_overlap=50      # Overlap so we don't lose context at boundaries
)

all_chunks = text_splitter.split_documents(sample_docs)

print(f"📊 Before chunking: {len(sample_docs)} documents")
print(f"📊 After chunking:  {len(all_chunks)} chunks")
print(f"📏 Chunk size: 200 tokens, Overlap: 50 tokens")
print()
print("Here's what the first chunk looks like:")
print("-" * 40)
print(f"   Content: {all_chunks[0].page_content[:100]}...")
print(f"   Source:  {all_chunks[0].metadata['source']}")
print()

# ─────────────── STEP 3: Create the Vector Filing Cabinet ───────────────

print("=" * 60)
print("🧠 STEP 3: Creating the Vector Filing Cabinet (FAISS)")
print("=" * 60)

# Initialize the embedding model
# This converts text into vectors (lists of numbers)
# Using Google's gemini-embedding-001 model
try:
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=google_api_key
    )
    
    # Create the vector store from our chunks
    # FAISS = Facebook AI Similarity Search — a LOCAL vector database
    # No cloud DB needed! Everything runs on your machine.
    vectorstore = FAISS.from_documents(
        documents=all_chunks,
        embedding=embeddings
    )
    
    print("✅ Vector filing cabinet created!")
    print(f"📦 {len(all_chunks)} chunks stored in FAISS")
    print()
    
except Exception as e:
    print(f"❌ Error creating vector store: {e}")
    print("   Tip: Make sure your Google API key is correct.")
    exit(1)

# 💡 BONUS CONCEPT: Persistence
# In a real system, you'd save your vector DB to disk so you don't
# re-embed everything each time. Uncomment these lines to try it:
#
#   vectorstore.save_local("faiss_index")
#   vectorstore = FAISS.load_local("faiss_index", embeddings)



# ─────────────── STEP 4: Search by Meaning ───────────────

print("=" * 60)
print("🔍 STEP 4: Searching the Filing Cabinet by Meaning")
print("=" * 60)

# Ask some questions
questions = [
    "What is RAG and how does it work?",
    "Tell me about the planets in our solar system",
    "How do vector databases store text?",
]

for question in questions:
    print(f"\n❓ Query: \"{question}\"")
    print("-" * 40)
    
    # Search for relevant chunks
    results = vectorstore.similarity_search(question, k=2)
    
    for i, doc in enumerate(results, 1):
        print(f"  Result #{i} (from {doc.metadata['source']}):")
        print(f"  {doc.page_content[:150].strip()}...")
        print()

# ─────────────── BONUS: Try your own query ───────────────

print("=" * 60)
print("🎯 BONUS: Ask your own question!")
print("=" * 60)

while True:
    user_query = input("\nEnter a question (or 'quit' to exit): ")
    if user_query.lower() in ('quit', 'q', 'exit'):
        break
    
    results = vectorstore.similarity_search(user_query, k=2)
    
    print(f"\n🔎 Found {len(results)} relevant chunks:")
    for i, doc in enumerate(results, 1):
        print(f"\n  Result #{i}:")
        print(f"  📁 Source: {doc.metadata['source']}")
        print(f"  📝 {doc.page_content.strip()[:200]}")
        print()
