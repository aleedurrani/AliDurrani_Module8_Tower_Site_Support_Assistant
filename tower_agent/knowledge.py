"""Knowledge base: section-aware chunking, FAISS (semantic), BM25 (keyword), hybrid fusion and reranking.

Basic variant   : FAISS semantic top-k, no filter.
Advanced variant: model metadata filter -> BM25 + FAISS (EnsembleRetriever, equal weights)
                  -> cross-encoder rerank -> top-k.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # LangChain 1.x moved legacy retrievers into langchain-classic
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:  # pragma: no cover
    from langchain.retrievers import EnsembleRetriever

from .config import DATA_ROOT, KB_DIR, KNOWN_MODELS, RERANK_MODEL, RETRIEVAL_CANDIDATES

SECTION_RE = re.compile(r"^((?:EM|TG|SOP)-\d{2}) \| (.+)$", re.MULTILINE)
MODEL_RE = re.compile(r"\b(NS-200|NS-220|GL-100)\b")
DOC_TYPES = {"EM": "equipment_manual", "TG": "troubleshooting_guide", "SOP": "safety_escalation_sop"}


def tokenize(text: str) -> list[str]:
    """Keep identifiers such as 'a-17' and 'ns-200' as single tokens (exact codes matter here)."""
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())


def normalize_model(model: str | None) -> str | None:
    if not model:
        return None
    m = model.strip().upper()
    if m not in KNOWN_MODELS:
        raise ValueError(f"Unknown equipment model '{model}'. Known models: {', '.join(KNOWN_MODELS)}.")
    return m


def _section_models(title: str, body: str) -> list[str]:
    in_title = sorted(set(MODEL_RE.findall(title)))
    return in_title or sorted(set(MODEL_RE.findall(body)))


def load_chunks() -> list[Document]:
    """One chunk per section (sections are short); longer sections are split. IDs are stable."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=100)
    chunks: list[Document] = []

    for path in sorted(KB_DIR.glob("*.txt")):
        text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        revision_match = re.search(r"Revision [^\n]+", text)
        revision = revision_match.group(0).strip() if revision_match else ""
        matches = list(SECTION_RE.finditer(text))

        for i, m in enumerate(matches):
            section_id, title = m.group(1), m.group(2).strip()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[m.end():end].strip()
            pieces = [body] if len(body) <= 900 else splitter.split_text(body)

            for n, piece in enumerate(pieces, start=1):
                chunks.append(Document(
                    page_content=f"[{section_id}] {title}\n{piece}",
                    metadata={
                        "chunk_id": f"{section_id}-c{n}",
                        "section_id": section_id,
                        "title": title,
                        "source_file": path.relative_to(DATA_ROOT).as_posix(),
                        "doc_type": DOC_TYPES[section_id.split("-")[0]],
                        "revision": revision,
                        "models": ",".join(_section_models(title, body)),
                    },
                ))
    if not chunks:
        raise RuntimeError(f"No knowledge-base sections found in {KB_DIR}")
    return chunks


def _passes_model(meta: dict, model: str | None) -> bool:
    """General sections (no model recorded) always pass; model-specific ones must match."""
    if not model:
        return True
    models = [x for x in meta.get("models", "").split(",") if x]
    return not models or model in models


@dataclass
class KnowledgeHit:
    doc: Document
    rerank_score: float | None = None


class KnowledgeBase:
    def __init__(self, embeddings, use_reranker: bool = True):
        self.chunks = load_chunks()
        self.store = FAISS.from_documents(self.chunks, embeddings)
        self.use_reranker = use_reranker
        self._reranker = None
        self.reranker_error: str | None = None
        self._ensembles: dict[str | None, EnsembleRetriever] = {}

    # ---------------------------------------------------------------- reranker (lazy)
    def _get_reranker(self):
        if self._reranker is None and self.use_reranker and self.reranker_error is None:
            try:
                from langchain_community.cross_encoders import HuggingFaceCrossEncoder
                self._reranker = HuggingFaceCrossEncoder(model_name=RERANK_MODEL)
            except Exception as e:  # missing sentence-transformers, offline, ...
                self.reranker_error = f"{type(e).__name__}: {e}"
        return self._reranker

    # ---------------------------------------------------------------- retrievers
    def _ensemble(self, model: str | None) -> EnsembleRetriever:
        if model not in self._ensembles:
            subset = [c for c in self.chunks if _passes_model(c.metadata, model)]
            bm25 = BM25Retriever.from_documents(subset, k=RETRIEVAL_CANDIDATES, preprocess_func=tokenize)
            dense = self.store.as_retriever(search_kwargs={
                "k": RETRIEVAL_CANDIDATES,
                "fetch_k": len(self.chunks),            # FAISS filters AFTER fetching fetch_k candidates
                "filter": lambda meta: _passes_model(meta, model),
            })
            self._ensembles[model] = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
        return self._ensembles[model]

    # ---------------------------------------------------------------- public search
    def search(self, query: str, k: int = 4, model: str | None = None, mode: str = "advanced") -> list[KnowledgeHit]:
        k = max(1, min(int(k), 6))
        model = normalize_model(model)

        if mode == "basic":
            docs = self.store.similarity_search(query, k=k)
            return [KnowledgeHit(d) for d in docs]

        candidates = self._ensemble(model).invoke(query)
        reranker = self._get_reranker()
        if reranker is None:
            return [KnowledgeHit(d) for d in candidates[:k]]

        scores = reranker.score([(query, d.page_content) for d in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:k]
        return [KnowledgeHit(d, float(s)) for d, s in ranked]


def format_hits(hits: list[KnowledgeHit], mode: str, model: str | None) -> str:
    if not hits:
        return "No relevant section found in the approved reference documents."
    header = f"retrieval_mode={mode}" + (f" | model_filter={model}" if model and mode != "basic" else "")
    parts = [header]
    for h in hits:
        m = h.doc.metadata
        score = f" | rerank_score={h.rerank_score:.2f}" if h.rerank_score is not None else ""
        parts.append(
            f"[chunk_id={m['chunk_id']} | section_id={m['section_id']} | source={m['source_file']} | "
            f"{m['revision']}{score}]\n{h.doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)
