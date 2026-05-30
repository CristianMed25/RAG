"""
ollama_embeddings.py - Wrapper para embeddings de Ollama.

Este módulo implementa un wrapper compatible con LangChain que utiliza
Ollama para generar embeddings localmente, sin necesidad de API keys externas.
"""

import os
import sys
from typing import List

from langchain_ollama import OllamaEmbeddings


def get_ollama_embeddings(model: str = "nomic-embed-text") -> OllamaEmbeddings:
    """Inicializa y retorna el modelo de embeddings de Ollama.

    Args:
        model: Nombre del modelo de embeddings (default: nomic-embed-text)

    Returns:
        Instancia de OllamaEmbeddings configurada.
    """
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    
    try:
        embeddings = OllamaEmbeddings(
            model=model,
            base_url=base_url
        )
        return embeddings
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a Ollama en {base_url}")
        print(f"[ERROR] Asegúrate de que Ollama esté corriendo: ollama serve")
        print(f"[ERROR] Detalles: {e}")
        sys.exit(1)
