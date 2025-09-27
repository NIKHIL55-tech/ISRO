#!/usr/bin/env python3
"""
Build embeddings and populate ChromaDB from processed crawl output.
Usage:
  python scripts/build_embeddings.py [path_to_json]
Defaults:
  data/processed/crawl_results_www_mosdac_gov_in.json
"""
import sys
import os

# Ensure project root is on sys.path so local packages import correctly
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.text_utils import load_documents
from src.generate_embeddings import DocumentEmbeddings

def main():
    json_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/crawl_results_www_mosdac_gov_in.json"
    if not os.path.exists(json_path):
        print(f"Input JSON not found: {json_path}")
        sys.exit(1)

    docs = load_documents(json_path)
    if not docs:
        print("No documents loaded. Exiting.")
        sys.exit(1)

    emb = DocumentEmbeddings(
        model_name='all-MiniLM-L6-v2',
        collection_name='mosdac_documents',
        persist_dir='data/vector_store_v2'
    )
    emb.process_documents(docs, chunk_size=500)
    print("\n✅ Embeddings built and stored in data/vector_store")

if __name__ == "__main__":
    main()
