from hashlib import blake2b
import json
from math import sqrt
import re
import urllib.error
import urllib.request

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.schemas import AskResponse, Source


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Ты отвечаешь на вопросы только по переданному контексту из PDF. "
            "Если ответа нет в контексте, честно скажи, что в документе нет данных "
            "для ответа. Отвечай кратко и по-русски.",
        ),
        (
            "human",
            "Контекст:\n{context}\n\nВопрос: {question}",
        ),
    ]
)

REFERENCE_MARKERS = (
    "список литературы",
    "references",
    "information about the authors",
    "информация об авторах",
    "поступила в редакцию",
    "received june",
)

OVERVIEW_QUESTIONS = (
    "о чем",
    "про что",
    "кратко",
    "суть",
    "тема",
    "аннотация",
)


class LocalHashEmbeddings(Embeddings):
    def __init__(self, dimensions: int = 1024) -> None:
        self._dimensions = dimensions

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        tokens = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
        for token in tokens:
            digest = blake2b(token.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign

        norm = sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


class OpenRouterEmbeddings(Embeddings):
    def __init__(self, model: str, api_key: str, base_url: str) -> None:
        self._model = model
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/embeddings"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        payload = json.dumps(
            {
                "model": self._model,
                "input": text,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self._endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8")
            raise RuntimeError(f"OpenRouter embeddings failed: {error.code} {body}") from error

        data = json.loads(body)
        embeddings = data.get("data") or []
        if not embeddings or "embedding" not in embeddings[0]:
            raise RuntimeError(f"OpenRouter embeddings returned no vectors: {body[:500]}")
        return embeddings[0]["embedding"]


class RagService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._vector_store: InMemoryVectorStore | None = None
        self._llm: ChatOpenAI | None = None
        self._chunks_count = 0

    @property
    def chunks_count(self) -> int:
        return self._chunks_count

    def build_index(self) -> None:
        self._validate_runtime_settings()

        loader = PyPDFLoader(str(self._settings.pdf_path))
        pages = loader.load()
        if not pages:
            raise RuntimeError(f"PDF has no readable pages: {self._settings.pdf_path}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._settings.chunk_size,
            chunk_overlap=self._settings.chunk_overlap,
        )
        chunks = splitter.split_documents(pages)
        if not chunks:
            raise RuntimeError(f"PDF produced no text chunks: {self._settings.pdf_path}")

        embeddings = self._create_embeddings()
        self._vector_store = InMemoryVectorStore.from_documents(chunks, embeddings)
        self._llm = ChatOpenAI(
            model=self._settings.chat_model,
            temperature=0,
            api_key=self._settings.resolved_chat_api_key,
            base_url=self._settings.resolved_chat_base_url,
        )
        self._chunks_count = len(chunks)

    def ask(self, question: str) -> AskResponse:
        clean_question = question.strip()
        if not clean_question:
            raise ValueError("Question must not be empty")

        vector_store = self._require_vector_store()
        docs = vector_store.similarity_search(
            clean_question,
            k=max(self._settings.top_k, self._settings.candidate_k),
        )
        docs = self._rerank_docs(clean_question, docs)[: self._settings.top_k]
        context = self._format_context(docs)

        prompt_value = RAG_PROMPT.invoke(
            {
                "context": context,
                "question": clean_question,
            }
        )
        response = self._require_llm().invoke(prompt_value)

        return AskResponse(
            answer=str(response.content),
            sources=[self._document_to_source(doc) for doc in docs],
        )

    def _validate_runtime_settings(self) -> None:
        if not self._settings.resolved_chat_api_key:
            raise RuntimeError(
                "OPENAI_CHAT_API_KEY or OPENAI_API_KEY is required. Create .env from .env.example."
            )
        if self._settings.embedding_provider in {"openai", "openrouter"} and not (
            self._settings.resolved_embedding_api_key
        ):
            raise RuntimeError(
                "OPENAI_EMBEDDING_API_KEY or OPENAI_API_KEY is required. Create .env from .env.example."
            )

        pdf_path = self._settings.pdf_path
        if not pdf_path.exists():
            raise RuntimeError(f"PDF file not found: {pdf_path}")
        if not pdf_path.is_file():
            raise RuntimeError(f"PDF path is not a file: {pdf_path}")

    def _create_embeddings(self) -> Embeddings:
        if self._settings.embedding_provider == "local":
            return LocalHashEmbeddings()
        if self._settings.embedding_provider == "openrouter":
            api_key = self._settings.resolved_embedding_api_key
            base_url = self._settings.resolved_embedding_base_url
            if not api_key or not base_url:
                raise RuntimeError("OpenRouter embeddings require an API key and base URL.")
            return OpenRouterEmbeddings(
                model=self._settings.embedding_model,
                api_key=api_key,
                base_url=base_url,
            )
        if self._settings.embedding_provider == "openai":
            return OpenAIEmbeddings(
                model=self._settings.embedding_model,
                api_key=self._settings.resolved_embedding_api_key,
                base_url=self._settings.resolved_embedding_base_url,
            )
        raise RuntimeError(
            "Unsupported EMBEDDING_PROVIDER. Use 'openrouter', 'openai', or 'local'."
        )

    def _require_vector_store(self) -> InMemoryVectorStore:
        if self._vector_store is None:
            raise RuntimeError("RAG index is not built yet")
        return self._vector_store

    def _require_llm(self) -> ChatOpenAI:
        if self._llm is None:
            raise RuntimeError("LLM is not initialized yet")
        return self._llm

    def _rerank_docs(self, question: str, docs: list[Document]) -> list[Document]:
        question_lower = question.lower()
        is_overview_question = any(marker in question_lower for marker in OVERVIEW_QUESTIONS)

        def score_doc(doc: Document) -> float:
            page = doc.metadata.get("page")
            page_number = page + 1 if isinstance(page, int) else 999
            text = doc.page_content.lower()

            score = 0.0
            if is_overview_question and page_number <= 3:
                score += 3.0
            if is_overview_question and "аннотация" in text:
                score += 2.0
            if is_overview_question and "использование метода rag" in text:
                score += 2.0
            if any(marker in text for marker in REFERENCE_MARKERS):
                score -= 5.0
            if is_overview_question and page_number >= 8:
                score -= 2.0
            return score

        return sorted(docs, key=score_doc, reverse=True)

    @staticmethod
    def _format_context(docs: list[Document]) -> str:
        blocks = []
        for doc in docs:
            page = doc.metadata.get("page")
            page_label = page + 1 if isinstance(page, int) else "unknown"
            blocks.append(f"[page {page_label}]\n{doc.page_content}")
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _document_to_source(doc: Document) -> Source:
        page = doc.metadata.get("page")
        return Source(
            page=page + 1 if isinstance(page, int) else None,
            text=RagService._shorten(doc.page_content),
        )

    @staticmethod
    def _shorten(text: str, limit: int = 500) -> str:
        normalized = " ".join(text.split())
        if len(normalized) <= limit:
            return normalized
        return f"{normalized[:limit].rstrip()}..."


def create_rag_service(settings: Settings) -> RagService:
    service = RagService(settings=settings)
    service.build_index()
    return service
