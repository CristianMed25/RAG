"""
ingest.py - Fase de Ingesta del sistema RAG.

Este módulo se encarga de:
1. Cargar documentos de texto desde el sistema de archivos.
2. Dividirlos en fragmentos (chunks) mediante un Text Splitter.
3. Generar embeddings utilizando Ollama (modelos locales).
4. Almacenar los vectores resultantes en una base de datos PGVector.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ollama_embeddings import get_ollama_embeddings

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = "rag_documents"
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 300
DATA_FILE = "SistemaSolarEscala.txt"


def load_document(file_path: str) -> list:
    """Carga un documento de texto y lo retorna como lista de Documentos."""
    if not os.path.exists(file_path):
        print(f"[ERROR] El archivo '{file_path}' no existe.")
        sys.exit(1)

    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    print(f"[OK] Documento cargado: {file_path} ({len(documents)} documento(s))")
    return documents


def split_documents(documents: list, chunk_size: int, chunk_overlap: int) -> list:
    """Divide los documentos en fragmentos más pequeños."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"[OK] Documentos divididos en {len(chunks)} fragmentos "
          f"(chunk_size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def get_embeddings():
    """Inicializa y retorna el modelo de embeddings de Ollama."""
    return get_ollama_embeddings(model="nomic-embed-text")


def get_vector_store(embeddings) -> PGVector:
    """Conecta con PGVector y retorna la instancia del vector store."""
    if not DATABASE_URL:
        print("[ERROR] La variable DATABASE_URL no está configurada.")
        sys.exit(1)

    try:
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        print(f"[OK] Conexión establecida con PGVector (colección: '{COLLECTION_NAME}')")
        return vector_store
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a PGVector: {e}")
        sys.exit(1)


def ingest(file_path: str = DATA_FILE) -> None:
    """Ejecuta el pipeline completo de ingesta."""
    print("=" * 60)
    print("  FASE DE INGESTA - Sistema RAG")
    print("=" * 60)

    documents = load_document(file_path)
    chunks = split_documents(documents, CHUNK_SIZE, CHUNK_OVERLAP)
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    print(f"[...] Almacenando {len(chunks)} fragmentos en PGVector...")
    vector_store.add_documents(chunks)
    print(f"[OK] {len(chunks)} fragmentos almacenados exitosamente.")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingesta de documentos para el sistema RAG")
    parser.add_argument("file", nargs="?", default=DATA_FILE, 
                       help="Ruta al archivo a procesar (.txt o .pdf). Por defecto: sample_data.txt")
    args = parser.parse_args()
    
    ingest(args.file)
