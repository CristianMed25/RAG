# Sistema RAG - Retrieval-Augmented Generation

Sistema modular de **Retrieval-Augmented Generation (RAG)** construido con Python, LangChain, LangGraph y PGVector. Desarrollado como entrega para la asignatura Introducción a los Sistemas Inteligentes.

El sistema procesa un documento de texto sobre la representación a escala del Sistema Solar en el campus de la Universidad Nacional de Colombia, permitiendo realizar consultas en lenguaje natural sobre su contenido.

---
## Información Académica
**Asignatura:** Introducción a los Sistemas Inteligentes

**Profesor:** Andres Ricardo Arevalo Murillo

**Integrantes del Grupo:**
- Andrés Felipe Alarcón Pulido
- Cristian Javier Medina Barrios
- Diego Esteban Ospina Ladino
- Juan David Serrano Ruiz
---

## Arquitectura del Proyecto

```
┌─────────────────────────────────────────────────────────────────┐
│                        Sistema RAG                              │
├────────────────────────────┬────────────────────────────────────┤
│      FASE DE INGESTA       │       FASE DE CONSULTA             │
│         (ingest.py)        │          (query.py)                │
├────────────────────────────┼────────────────────────────────────┤
│  1. Cargar documento TXT   │  1. Recibir pregunta del usuario   │
│  2. Dividir en chunks      │  2. Generar embedding de consulta  │
│  3. Generar embeddings     │  3. Buscar vectores similares      │
│  4. Almacenar en PGVector  │  4. Construir prompt con contexto  │
│                            │  5. Generar respuesta con LLM      │
└─────────────┬──────────────┴──────────────┬─────────────────────┘
              │                             │
              ▼                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PGVector (PostgreSQL)                       │
│              Almacén de vectores y metadatos                    │
└─────────────────────────────────────────────────────────────────┘
              │                             │
              ▼                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Ollama (Modelos Locales)                      │
│   Embeddings: nomic-embed-text  |  LLM: llama3.2               │
└─────────────────────────────────────────────────────────────────┘
```

### Flujo de LangGraph

```
         ┌───────────┐         ┌───────────┐
  ─────▶ │  retrieve │ ──────▶ │  generate │ ──────▶ END
         └───────────┘         └───────────┘
```

El grafo de LangGraph orquesta dos nodos:
- **retrieve**: Busca los `TOP_K` fragmentos más similares a la pregunta en PGVector.
- **generate**: Construye un prompt con el contexto recuperado y genera la respuesta usando el LLM.

---

## Estructura de Archivos

```
RAG/
├── docker-compose.yml         # Configuración de PGVector con Docker
├── requirements.txt           # Dependencias de Python
├── .env.example               # Plantilla de variables de entorno
├── .gitignore                 # Archivos ignorados por Git
├── SistemaSolarEscala.txt     # Documento de texto de entrada
├── ollama_embeddings.py       # Wrapper para embeddings de Ollama
├── ingest.py                  # Script de ingesta de documentos
├── query.py                   # Script de consulta RAG con LangGraph
├── clean_db.py                # Script para limpiar la base de datos
└── README.md                  # Documentación del proyecto
```

---

## Requisitos Previos

- **Python** 3.10 o superior
- **Docker** y **Docker Compose**
- **Ollama** instalado (https://ollama.com/download)

---

## Instrucciones de Instalación y Ejecución

### 1. Clonar el repositorio y configurar el entorno

```bash
git clone <url-del-repositorio>
cd RAG
```

### 2. Crear y activar un entorno virtual

```bash
python -m venv .venv

# En Windows (PowerShell):
.venv\Scripts\Activate.ps1

# En Linux/macOS:
source .venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno

Copiar la plantilla `.env.example` a `.env`:

```bash
cp .env.example .env
```

El archivo `.env` debe contener:

```env
OLLAMA_BASE_URL=http://localhost:11434
DATABASE_URL=postgresql+psycopg://rag_user:rag_password@localhost:5433/rag_db
```

### 5. Instalar y configurar Ollama

1. Descarga Ollama desde https://ollama.com/download
2. Instala y ejecuta Ollama
3. Descarga los modelos necesarios:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

Verificar que Ollama esté corriendo:

```bash
ollama list
```

### 6. Levantar la base de datos con Docker

```bash
docker compose up -d
```

Verificar que el contenedor está corriendo:

```bash
docker compose ps
```

### 7. Ejecutar la fase de ingesta

```bash
python ingest.py
```

Para procesar un archivo de texto diferente:

```bash
python ingest.py mi_documento.txt
```

### 8. Ejecutar la fase de consulta

```bash
python query.py
```

---

## Ejemplos de Entrada/Salida

### Ejecución de `ingest.py`

```
$ python ingest.py

============================================================
  FASE DE INGESTA - Sistema RAG
============================================================
[OK] Documento cargado: SistemaSolarEscala.txt (1 documento(s))
[OK] Documentos divididos en 6 fragmentos (chunk_size=1500, overlap=300)
[OK] Conexión establecida con PGVector (colección: 'rag_documents')
[...] Almacenando 6 fragmentos en PGVector...
[OK] 6 fragmentos almacenados exitosamente.
============================================================
```

### Ejecución de `query.py`

```
$ python query.py

============================================================
  FASE DE CONSULTA - Sistema RAG con LangGraph
============================================================

>>> Pregunta: ¿Cuál es el tema principal del documento?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
El tema principal del documento es la representación a escala del Sistema
Solar en un espacio familiar, utilizando una selección de escala y factores
de conversión para calcular las distancias y tamaños de los cuerpos celestes.
El objetivo es proporcionar una percepción manejable de las proporciones y
distancias del Sistema Solar para una persona promedio.
------------------------------------------------------------

>>> Pregunta: ¿Cuáles son las conclusiones más importantes?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
Basándome en el contexto proporcionado, puedo inferir que las conclusiones
más importantes del proyecto son:

1. El Sistema Solar puede ser representado de manera manejable y comprensible
   en un espacio familiar, como el campus de la Universidad Nacional de
   Colombia (UNAL), mediante una reducción proporcional de tamaños y distancias.
2. La selección de escala permitió que se cupiera todo el Sistema Solar dentro
   del límite del campus, lo que facilita la identificación de las proporciones
   y distancias.
3. El proyecto proporcionó una percepción manejable de las proporciones y
   distancias para una persona promedio, lo que puede ser beneficioso para la
   educación y la comprensión del Sistema Solar.
4. La metodología de reducción proporcional permite calcular conversiones a
   unidades visibles durante un recorrido a pie, lo que facilita la
   visualización y el entendimiento del Sistema Solar.
------------------------------------------------------------

>>> Pregunta: ¿Cuál fue el factor de conversión definitivo que el equipo
calculó para adaptar los diámetros de los planetas a centímetros?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
No se proporciona información específica sobre un factor de conversión único
en el contexto dado. Sin embargo, se mencionan dos factores de conversión:

- Factor para conversión de tamaños a Centímetros: 5,267.981389
- Factor para conversión de distancias a Metros: 526,798.1389

Estos factores se utilizaron para adaptar las distancias y tamaños de los
planetas a unidades manejables en el recorrido del proyecto.
------------------------------------------------------------

>>> Pregunta: Según el proyecto, ¿qué objetos cotidianos fueron seleccionados
para representar a la Tierra y a Júpiter, y cuáles son sus tamaños a escala?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
Según el proyecto, la Tierra fue representada por un ojo humano, con un tamaño
de 2.41 cm a escala, mientras que Júpiter fue representado por un frisbee, con
un tamaño de 26.54 cm a escala.
------------------------------------------------------------

>>> Pregunta: ¿Cuál es la distancia total del recorrido a través de la
universidad (Distancia 1) establecida para que el Sistema Solar cupiera en
el campus?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
Según el contexto proporcionado, la Distancia 1 (Recorrido UNAL) se midió con
Google Earth y es igual a 8.543.54 Metros.
------------------------------------------------------------

>>> Pregunta: Además de ser el planeta con más satélites naturales, ¿qué
característica meteorológica única presenta el polo norte de Saturno y qué
sonda la observó?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
Esta información no se encuentra en los documentos proporcionados. El contexto
menciona que Saturno es un gigante gaseoso con una gran cantidad de satélites
naturales, pero no se menciona específicamente su característica meteorológica
única ni la sonda que lo observó.
------------------------------------------------------------

>>> Pregunta: ¿Cuál es el propósito principal de diseñar esta representación
a escala del Sistema Solar utilizando el campus de la Universidad Nacional
de Colombia?
[retrieve] 6 documentos recuperados.
[generate] Respuesta generada.

>>> Respuesta:
El propósito principal de diseñar esta representación a escala del Sistema
Solar utilizando el campus de la Universidad Nacional de Colombia es permitir
una percepción manejable de sus proporciones y distancias para una persona
promedio, facilitando la comprensión de la ingente escala de los planetas en
un entorno familiar.
------------------------------------------------------------
```

---

## Detalle Técnico

### Parámetros de Ingesta

| Parámetro       | Valor | Descripción                              |
|-----------------|-------|------------------------------------------|
| `CHUNK_SIZE`    | 1500  | Tamaño máximo de cada fragmento          |
| `CHUNK_OVERLAP` | 300   | Solapamiento entre fragmentos consecutivos |
| `COLLECTION`    | `rag_documents` | Nombre de la colección en PGVector |

### Parámetros de Consulta

| Parámetro     | Valor                | Descripción                          |
|---------------|----------------------|--------------------------------------|
| `TOP_K`       | 12                   | Número de fragmentos a recuperar     |
| `LLM`         | `llama3.2`           | Modelo de lenguaje para generación   |
| `Embedding`   | `nomic-embed-text`   | Modelo de embeddings de Ollama       |
| `Temperatura` | 0                    | Determinismo en la generación        |
| `num_ctx`     | 16384                | Ventana de contexto del LLM          |

### Manejo de Errores

El sistema incluye validaciones para:
- Archivo de datos inexistente.
- Variables de entorno no configuradas (`OLLAMA_BASE_URL`, `DATABASE_URL`).
- Fallos de conexión a la base de datos PGVector.
- Fallos de conexión a Ollama (verificar que `ollama serve` esté corriendo).

---

## Tecnologías Utilizadas

| Tecnología       | Rol                                    |
|------------------|----------------------------------------|
| **LangChain**    | Framework de orquestación LLM          |
| **LangGraph**    | Grafo de estados para el pipeline RAG  |
| **PGVector**     | Base de datos vectorial (PostgreSQL)   |
| **Ollama**       | Modelos LLM y embeddings locales       |
| **Docker**       | Contenedor de la base de datos         |
| **python-dotenv**| Gestión de variables de entorno        |

---