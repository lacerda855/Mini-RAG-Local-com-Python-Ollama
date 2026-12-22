import json
from pathlib import Path
from typing import TypedDict

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"
DOCS_DIR = Path("docs")


class Chunk(TypedDict):
    source: str
    content: str


class ScoredChunk(Chunk):
    score: float


class Answer(TypedDict):
    resumo: str
    fontes: list[str]
    confianca: str


def load_chunks(docs_dir: Path, chunk_size: int = 500) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")

    chunks: list[Chunk] = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        for start in range(0, len(text), chunk_size):
            content = text[start : start + chunk_size].strip()
            if content:
                chunks.append({"source": path.name, "content": content})
    return chunks


def retrieve_top_k(
    query: str, chunks: list[Chunk], k: int = 3
) -> list[ScoredChunk]:
    if k <= 0:
        raise ValueError("k deve ser maior que zero.")
    if not chunks or not query.strip():
        return []

    vectorizer = TfidfVectorizer()
    analyzer = vectorizer.build_analyzer()
    analyzed_documents = [
        (index, chunk["content"])
        for index, chunk in enumerate(chunks)
        if analyzer(chunk["content"])
    ]
    if not analyzed_documents or not analyzer(query):
        return []

    document_indices = [index for index, _ in analyzed_documents]
    tfidf_matrix = vectorizer.fit_transform(
        [content for _, content in analyzed_documents]
    )
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    top_indices = scores.argsort()[::-1][:k]

    results: list[ScoredChunk] = []
    for result_index in top_indices:
        score = float(scores[result_index])
        if score > 0:
            chunk = chunks[document_indices[result_index]]
            results.append({**chunk, "score": round(score, 4)})
    return results


def ask_ollama(query: str, context_chunks: list[ScoredChunk]) -> Answer:
    if not context_chunks:
        raise ValueError("É necessário fornecer ao menos um trecho de contexto.")

    context_text = "\n\n".join(
        f"[Fonte: {chunk['source']} | Relevância: {chunk['score']}]\n"
        f"{chunk['content']}"
        for chunk in context_chunks
    )
    prompt = f"""
Você é um assistente técnico de análise documental.
Responda APENAS com base no contexto fornecido abaixo.
Se a informação não estiver no contexto, informe "Não encontrado nos documentos".

Devolva a resposta estritamente em JSON com as chaves:

- "resumo": resposta objetiva
- "fontes": lista de nomes dos arquivos utilizados
- "confianca": "alta", "media" ou "baixa"

CONTEXTO:
{context_text}

PERGUNTA:
{query}
""".strip()

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        },
        timeout=60,
    )
    response.raise_for_status()
    response_body = response.json()
    if not isinstance(response_body, dict):
        raise ValueError("A resposta do Ollama deve ser um objeto JSON.")
    raw_response = response_body.get("response")
    if not isinstance(raw_response, str):
        raise ValueError("A resposta do Ollama não contém um JSON em 'response'.")

    result = json.loads(raw_response)
    if not isinstance(result, dict):
        raise ValueError("A resposta do Ollama deve ser um objeto JSON.")
    if set(result) != {"resumo", "fontes", "confianca"}:
        raise ValueError("O JSON deve conter apenas resumo, fontes e confianca.")
    if not isinstance(result["resumo"], str):
        raise ValueError("'resumo' deve ser uma string.")
    if not isinstance(result["fontes"], list) or not all(
        isinstance(source, str) for source in result["fontes"]
    ):
        raise ValueError("'fontes' deve ser uma lista de strings.")
    if result["confianca"] not in ("alta", "media", "baixa"):
        raise ValueError("'confianca' deve ser alta, media ou baixa.")

    return result


def main() -> None:
    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True)
        (DOCS_DIR / "exemplo.txt").write_text(
            "O projeto utiliza Python e SQL para perfilamento, qualidade e "
            "reconciliação de bases de dados, observando a governança e a "
            "privacidade das informações.",
            encoding="utf-8",
        )

    chunks = load_chunks(DOCS_DIR)
    if not chunks:
        print(f"Nenhum arquivo .txt encontrado em {DOCS_DIR}.")
        return

    question = input("Digite sua pergunta: ").strip()
    relevant_chunks = retrieve_top_k(question, chunks, k=3)
    if not relevant_chunks:
        print("Nenhum trecho relevante encontrado nos documentos.")
        return

    result = ask_ollama(question, relevant_chunks)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
