---
title: Corrective RAG
emoji: 🔄
colorFrom: indigo
colorTo: violet
sdk: streamlit
sdk_version: 1.41.1
app_file: app.py
pinned: false
---

# 🔄 Corrective RAG

An agentic, self-correcting Retrieval-Augmented Generation pipeline with relevance grading, query rewriting, web search fallback, and structured Pydantic output.

## Features
- 📥 **Vector Retrieval** — Qdrant in-memory + HuggingFace embeddings
- 🧪 **LLM Grading** — Groq (Llama 3.3 70B) judges document relevance
- ✏️ **Query Rewriting** — Auto-improves vague queries for better search
- 🌐 **Web Search Fallback** — Tavily API fallback when vector docs are insufficient
- 📋 **Structured Output** — Pydantic-enforced JSON with source citations

## Tech Stack
LangGraph · LangChain · Qdrant · Groq (Llama 3.3 70B) · HuggingFace · Streamlit · Pydantic
