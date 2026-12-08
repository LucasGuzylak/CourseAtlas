from dataclasses import dataclass
from pathlib import Path

from courseatlas import chunking, config, db, embeddings, llm, parsing, vectorstore
from courseatlas.schemas import AnswerResult, Chunk, IngestResult, Message


@dataclass
class PageInspection:
    """Side-by-side view of one page: rendered slide, raw text, stored chunks."""

    page: int
    document: str
    image_bytes: bytes | None
    extracted_text: str
    chunks: list[Chunk]


def _resolve_document_name(doc_id: str, fallback: str) -> str:
    # Prefer the original upload name over the UUID filename on disk.
    doc = db.get_document(doc_id)
    if doc and doc.get("filename"):
        return str(doc["filename"])
    return fallback


def ingest(
    class_id: str,
    doc_id: str,
    file_path: str | Path,
    document_name: str | None = None,
) -> IngestResult:
    """Full ingest path: extract, chunk, embed, then store in Chroma."""
    path = Path(file_path)
    display_name = document_name or _resolve_document_name(doc_id, path.name)

    pages = parsing.extract_pages(path)
    chunks = chunking.chunk_pages(
        class_id=class_id,
        doc_id=doc_id,
        document=display_name,
        pages=pages,
    )

    if chunks:
        vectors = embeddings.embed_documents([c.text for c in chunks])
        vectorstore.upsert_chunks(chunks, vectors)

    return IngestResult(
        doc_id=doc_id,
        num_pages=len(pages),
        num_chunks=len(chunks),
    )


def delete_document(class_id: str, doc_id: str) -> None:
    """Drop this document's vectors only; the app handles SQLite and the file."""
    vectorstore.delete_document(class_id=class_id, doc_id=doc_id)


def retrieve(class_id: str, query: str, k: int = 5) -> list[Chunk]:
    """Embed the question, search this class only, optionally rerank to top-k."""
    if not query.strip():
        return []

    query_vec = embeddings.embed_query(query)
    # Pull more candidates when reranking so the cross-encoder has room to choose.
    fetch_k = config.RERANK_CANDIDATES if config.USE_RERANKER else k
    chunks = vectorstore.query_chunks(class_id=class_id, query_embedding=query_vec, k=fetch_k)

    for chunk in chunks:
        chunk.document = _resolve_document_name(chunk.doc_id, chunk.document)

    if config.USE_RERANKER and chunks:
        chunks = embeddings.rerank(query=query, chunks=chunks, top_k=k)

    return chunks[:k]


def answer(class_id: str, query: str, history: list[Message]) -> AnswerResult:
    """Rewrite follow-ups for search, retrieve grounded chunks, then generate a cited answer."""
    # Search uses the rewritten query; the LLM still answers the student's original wording.
    search_query = llm.rewrite_query(query, history)
    chunks = retrieve(class_id=class_id, query=search_query, k=config.DEFAULT_TOP_K)
    return llm.generate_answer(query=query, chunks=chunks, history=history)


def inspect_page(
    class_id: str,
    doc_id: str,
    file_path: str | Path,
    page: int,
    document_name: str | None = None,
) -> PageInspection:
    """Build the Slide Inspector view: image, extracted text, and chunk cards."""
    path = Path(file_path)
    display_name = document_name or _resolve_document_name(doc_id, path.name)
    page_content = parsing.extract_single_page(path, page)
    image_bytes = parsing.render_page_image(path, page)
    stored_chunks = vectorstore.get_document_chunks(class_id=class_id, doc_id=doc_id, page=page)
    for chunk in stored_chunks:
        chunk.document = display_name

    return PageInspection(
        page=page,
        document=display_name,
        image_bytes=image_bytes,
        extracted_text=page_content.text,
        chunks=stored_chunks,
    )
