"""Retrieval pipeline for knowledge base search.

Exports:
  - DenseRetriever       – flat dense embedding retrieval (FAISS)
  - LightRAGRetriever    – dual-level graph + dense retrieval (LightRAG)
  - GraphIndexBuilder    – builds knowledge graphs from chunk metadata
  - KnowledgeGraph       – in-memory graph data structure
  - GraphRetrievedChunk  – retrieval result with graph context
  - RetrievedChunk       – base retrieval result
  - preprocess_query     – PII stripping and normalization
  - expand_query         – (stub) query expansion
  - classify_query_scope – determine local / global / hybrid retrieval mode
"""
from src.retrieval.dense import DenseRetriever, RetrievedChunk
from src.retrieval.graph_indexer import GraphIndexBuilder, KnowledgeGraph
from src.retrieval.graph_retriever import GraphRetrievedChunk, LightRAGRetriever
from src.retrieval.query_processor import (
    classify_query_scope,
    expand_query,
    preprocess_query,
)

__all__ = [
    "DenseRetriever",
    "GraphIndexBuilder",
    "GraphRetrievedChunk",
    "KnowledgeGraph",
    "LightRAGRetriever",
    "RetrievedChunk",
    "classify_query_scope",
    "expand_query",
    "preprocess_query",
]
