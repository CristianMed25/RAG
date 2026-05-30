"""
query.py - Fase de Consulta del sistema RAG con LangGraph.

Este módulo implementa un grafo de LangGraph que orquesta:
1. La recuperación de documentos relevantes desde PGVector.
2. La generación de respuestas usando un LLM con el contexto recuperado.
"""

import os
import sys

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_postgres import PGVector
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from ollama_embeddings import get_ollama_embeddings

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
COLLECTION_NAME = "rag_documents"
TOP_K = 12

SYSTEM_PROMPT = """Eres un asistente de investigación que responde preguntas basándose en el contexto proporcionado.

REGLAS:
1. Usa la información del contexto para responder de manera completa
2. Puedes sintetizar información de múltiples partes del contexto
3. Puedes hacer inferencias razonables basadas en el contenido
4. Si el contexto contiene datos específicos (porcentajes, números, nombres, fechas), cítalos textualmente
5. Si la información NO está relacionada con el tema del contexto, di: "Esta información no se encuentra en los documentos proporcionados"
6. Evita respuestas genéricas o de relleno que no estén respaldadas por el contexto

Contexto:
{context}

Pregunta: {question}

Respuesta:"""


class RAGState(TypedDict):
    """Estado que fluye a través del grafo de LangGraph."""
    question: str
    context: str
    answer: str


def get_vector_store() -> PGVector:
    """Conecta con PGVector y retorna la instancia del vector store."""
    if not DATABASE_URL:
        print("[ERROR] La variable DATABASE_URL no está configurada.")
        sys.exit(1)

    try:
        embeddings = get_ollama_embeddings(model="nomic-embed-text")
        vector_store = PGVector(
            embeddings=embeddings,
            collection_name=COLLECTION_NAME,
            connection=DATABASE_URL,
            use_jsonb=True,
        )
        return vector_store
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a PGVector: {e}")
        sys.exit(1)


def retrieve_node(state: RAGState) -> dict:
    """Nodo de recuperación: busca documentos relevantes en PGVector."""
    vector_store = get_vector_store()
    docs = vector_store.similarity_search(state["question"], k=TOP_K)
    context = "\n\n".join(doc.page_content for doc in docs)
    print(f"[retrieve] {len(docs)} documentos recuperados.")
    return {"context": context}


def generate_node(state: RAGState) -> dict:
    """Nodo de generación: construye el prompt y llama al LLM."""
    prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
    llm = ChatOllama(
        model="llama3.2",
        temperature=0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        num_ctx=16384
    )
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": state["context"],
        "question": state["question"],
    })
    print("[generate] Respuesta generada.")
    return {"answer": answer}


def build_graph() -> StateGraph:
    """Construye y compila el grafo RAG con LangGraph."""
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("generate", generate_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def query(question: str) -> str:
    """Ejecuta una consulta RAG completa y retorna la respuesta."""
    app = build_graph()
    result = app.invoke({
        "question": question,
        "context": "",
        "answer": "",
    })
    return result["answer"]


if __name__ == "__main__":
    print("=" * 60)
    print("  FASE DE CONSULTA - Sistema RAG con LangGraph")
    print("=" * 60)

    test_questions = [
        # Preguntas sobre el documento PDF
        # (Personaliza estas preguntas según el contenido de tu PDF)
        "¿Cuál es el tema principal del documento?",
        "¿Cuáles son las conclusiones más importantes?",
        # Preguntas sobre el documento PDF (El Sistema Solar a Escala)
        "¿Cuál fue el factor de conversión definitivo que el equipo calculó para adaptar los diámetros de los planetas a centímetros?",
        "Según el proyecto, ¿qué objetos cotidianos fueron seleccionados para representar a la Tierra y a Júpiter, y cuáles son sus tamaños a escala?",
        "¿Cuál es la distancia total del recorrido a través de la universidad (Distancia 1) establecida para que el Sistema Solar cupiera en el campus?",
        "Además de ser el planeta con más satélites naturales, ¿qué característica meteorológica única presenta el polo norte de Saturno y qué sonda la observó?",
        "¿Cuál es el propósito principal de diseñar esta representación a escala del Sistema Solar utilizando el campus de la Universidad Nacional de Colombia?"
]

    for q in test_questions:
        print(f"\n>>> Pregunta: {q}")
        answer = query(q)
        print(f"\n>>> Respuesta:\n{answer}")
        print("-" * 60)
