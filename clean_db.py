"""
clean_db.py - Script para limpiar la base de datos de vectores.

Este script elimina todos los vectores almacenados en PGVector
para permitir una ingesta limpia de nuevos documentos.
"""

import os
import sys
from dotenv import load_dotenv
from langchain_postgres import PGVector
from ollama_embeddings import get_ollama_embeddings

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = "rag_documents"


def clean_database():
    """Elimina todos los vectores de la colección."""
    if not DATABASE_URL:
        print("[ERROR] La variable DATABASE_URL no está configurada.")
        sys.exit(1)

    print("=" * 60)
    print("  LIMPIEZA DE BASE DE DATOS")
    print("=" * 60)
    
    try:
        embeddings = get_ollama_embeddings()
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        
        print(f"[...] Eliminando colección '{COLLECTION_NAME}'...")
        vector_store.drop_tables()
        print(f"[OK] Colección eliminada exitosamente.")
        print("=" * 60)
        
    except Exception as e:
        print(f"[ERROR] No se pudo limpiar la base de datos: {e}")
        sys.exit(1)


if __name__ == "__main__":
    clean_database()
