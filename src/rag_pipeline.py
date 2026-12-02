"""
Diabetic Retinopathy Medical Knowledge Retrieval (RAG) Pipeline.

Implements step-by-step transparent RAG:
  1. Load curated clinical DR text documents from data/knowledge_base/
  2. Semantic text chunking (paragraph & section aware)
  3. Dense vector embeddings via SentenceTransformers ('all-MiniLM-L6-v2')
  4. L2-normalization for exact Cosine Similarity
  5. FAISS vector indexing (IndexFlatIP / IndexFlatL2 equivalence)
  6. Query embedding & top-k semantic similarity retrieval

Usage:
  # Build index:
  python src/rag_pipeline.py --build

  # Test query:
  python src/rag_pipeline.py --query "Moderate DR clinical signs and referral timeline"
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
RAG_INDEX_DIR = PROJECT_ROOT / "outputs" / "rag_index"
INDEX_FILE = RAG_INDEX_DIR / "dr_knowledge.faiss"
METADATA_FILE = RAG_INDEX_DIR / "dr_chunks_metadata.json"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 4


class DRKnowledgeRetriever:
    """
    Transparent FAISS-based RAG Retriever for Diabetic Retinopathy clinical guidelines.
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        kb_dir: Path = KB_DIR,
        index_dir: Path = RAG_INDEX_DIR,
    ):
        self.kb_dir = Path(kb_dir)
        self.index_dir = Path(index_dir)
        self.index_file = self.index_dir / "dr_knowledge.faiss"
        self.metadata_file = self.index_dir / "dr_chunks_metadata.json"

        print(f"[RAG] Initializing SentenceTransformer model: {model_name}")
        self.embedder = SentenceTransformer(model_name)
        self.embedding_dim = self.embedder.get_sentence_embedding_dimension()

        self.index = None
        self.chunks_metadata = []

        if self.index_file.exists() and self.metadata_file.exists():
            self.load_index()

    def chunk_document(self, text: str, source_name: str) -> List[Dict]:
        """
        Split clinical markdown/text documents into semantic chunks by headers and paragraphs.
        """
        chunks = []
        lines = text.split("\n")
        current_section = "General Overview"
        current_buffer = []

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("## ") or stripped.startswith("# "):
                # Flush existing buffer
                if current_buffer:
                    chunk_text = "\n".join(current_buffer).strip()
                    if len(chunk_text) > 60:
                        chunks.append({
                            "source": source_name,
                            "section": current_section,
                            "text": chunk_text,
                        })
                    current_buffer = []
                current_section = stripped.lstrip("#").strip()
            elif stripped:
                current_buffer.append(stripped)
            else:
                # Blank line - potential paragraph break
                if len("\n".join(current_buffer)) > 400:
                    chunk_text = "\n".join(current_buffer).strip()
                    chunks.append({
                        "source": source_name,
                        "section": current_section,
                        "text": chunk_text,
                    })
                    current_buffer = []

        if current_buffer:
            chunk_text = "\n".join(current_buffer).strip()
            if len(chunk_text) > 40:
                chunks.append({
                    "source": source_name,
                    "section": current_section,
                    "text": chunk_text,
                })

        return chunks

    def build_index(self):
        """
        Load all KB documents, generate chunks, compute embeddings, normalize, and save to FAISS.
        """
        print(f"[RAG] Scanning knowledge base directory: {self.kb_dir}")
        doc_files = sorted(self.kb_dir.glob("*.txt")) + sorted(self.kb_dir.glob("*.md"))

        if not doc_files:
            raise FileNotFoundError(f"No .txt or .md documents found in {self.kb_dir}")

        all_chunks = []
        for doc_file in doc_files:
            with open(doc_file, "r", encoding="utf-8") as f:
                content = f.read()
            chunks = self.chunk_document(content, doc_file.name)
            all_chunks.extend(chunks)
            print(f"  - Loaded {doc_file.name}: {len(chunks)} chunks")

        print(f"[RAG] Total semantic chunks created: {len(all_chunks)}")

        # Extract chunk texts for embedding
        chunk_texts = [
            f"Section: {c['section']}\nSource: {c['source']}\n{c['text']}"
            for c in all_chunks
        ]

        print(f"[RAG] Generating dense embeddings ({self.embedding_dim} dim)...")
        embeddings = self.embedder.encode(
            chunk_texts,
            convert_to_numpy=True,
            show_progress_bar=True,
            normalize_embeddings=True,  # L2 normalize so cosine similarity = inner product
        ).astype(np.float32)

        # Build FAISS IndexFlatIP (Inner Product on L2-normalized vectors is exact Cosine Similarity)
        # Note: For normalized vectors x, y: ||x - y||^2 = 2 - 2(x·y)
        # Maximizing Inner Product is mathematically identical to minimizing Euclidean distance.
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)
        self.chunks_metadata = all_chunks

        # Save to disk
        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_file))

        with open(self.metadata_file, "w", encoding="utf-8") as f:
            json.dump(self.chunks_metadata, f, indent=2, ensure_ascii=False)

        print(f"[RAG] Index saved successfully:")
        print(f"  FAISS index: {self.index_file} ({self.index.ntotal} vectors)")
        print(f"  Metadata:    {self.metadata_file}")

    def load_index(self):
        """Load pre-built FAISS index and chunk metadata from disk."""
        print(f"[RAG] Loading FAISS index from {self.index_file}")
        self.index = faiss.read_index(str(self.index_file))

        with open(self.metadata_file, "r", encoding="utf-8") as f:
            self.chunks_metadata = json.load(f)

        print(f"[RAG] Loaded index with {self.index.ntotal} vectors and {len(self.chunks_metadata)} chunks.")

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[Dict]:
        """
        Retrieve the top-k most semantically relevant clinical knowledge chunks for a query.
        """
        if self.index is None:
            if self.index_file.exists():
                self.load_index()
            else:
                self.build_index()

        # Generate query embedding and L2 normalize
        query_vector = self.embedder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        # Similarity search in FAISS
        scores, indices = self.index.search(query_vector, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.chunks_metadata):
                continue
            item = dict(self.chunks_metadata[idx])
            item["similarity_score"] = float(score)
            results.append(item)

        return results

    def retrieve_for_prediction(
        self,
        predicted_class_name: str,
        confidence: float,
        visual_findings: str = "",
        top_k: int = DEFAULT_TOP_K,
    ) -> List[Dict]:
        """
        Formulate a rich clinical query tailored to the RMT-T prediction and retrieve relevant guidance.
        """
        query_parts = [
            f"Diabetic retinopathy severity {predicted_class_name}",
            f"clinical signs lesions features ICDR definition {predicted_class_name}",
            f"management screening guidelines referral timeline for {predicted_class_name}",
        ]
        if visual_findings:
            query_parts.append(visual_findings)

        combined_query = " | ".join(query_parts)
        return self.retrieve(combined_query, top_k=top_k)


def format_retrieved_context_for_prompt(retrieved_chunks: List[Dict]) -> str:
    """Format retrieved knowledge chunks into structured medical context for LLM prompting."""
    formatted_sections = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk.get("source", "Clinical Guidelines")
        section = chunk.get("section", "Medical Reference")
        text = chunk.get("text", "")
        score = chunk.get("similarity_score", 0.0)
        formatted_sections.append(
            f"--- [Evidence Chk {i}] (Source: {source} | Section: {section} | Relevance: {score:.3f}) ---\n{text}"
        )
    return "\n\n".join(formatted_sections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DR Knowledge Base RAG Retriever")
    parser.add_argument("--build", action="store_true", help="Build or rebuild the FAISS index")
    parser.add_argument("--query", type=str, default=None, help="Query string to search")
    parser.add_argument("--top_k", type=int, default=3, help="Number of chunks to retrieve")
    args = parser.parse_args()

    retriever = DRKnowledgeRetriever()

    if args.build or not retriever.index_file.exists():
        retriever.build_index()

    test_queries = [
        args.query if args.query else "Moderate NPDR retinal lesions, cotton wool spots, and referral timeframe",
        "Severe NPDR 4-2-1 rule and risk of proliferative conversion",
        "Proliferative diabetic retinopathy neovascularization vitrectomy and laser photocoagulation",
    ] if not args.query else [args.query]

    for q in test_queries:
        print(f"\n=======================================================")
        print(f"QUERY: {q}")
        print(f"=======================================================")
        results = retriever.retrieve(q, top_k=args.top_k)
        for rank, res in enumerate(results, 1):
            print(f"\n[Rank {rank}] Score: {res['similarity_score']:.4f} | Source: {res['source']} -> {res['section']}")
            print(f"{res['text'][:250]}...")
