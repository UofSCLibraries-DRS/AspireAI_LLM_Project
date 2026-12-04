from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from .base import Chatbot, ChatbotSource, TextSource
from .bedrock import BedrockChatbot
from .conversation import (
    ConversationTurn,
    conversation_prompt,
    format_context,
    recent_context,
)

# torch is only needed by E5QueryEmbedder (vector retrieval), which the API
# doesn't use. It's in the optional "embeddings" dependency group, so import it
# where it's used and keep keyword RAG working without it.
if TYPE_CHECKING:
    import torch

DEFAULT_KEYWORD_PROMPT = """You are generating a BM25 search query for a document
retriever. Follow these instructions exactly:

- Select at most {keyword_count} concise keywords or short noun phrases.
- Prefer distinctive names, events, places, dates, and domain terminology.
- Return one comma-separated line and nothing else.
- Do not answer the question.
- Do not include commentary, labels, numbering, or Markdown.

<question>
{query}
</question>"""

EMBEDDING_MODEL = "intfloat/e5-base-v2"
EMBEDDING_SIZE = 768
QUERY_PREFIX = "query: "
SearchField = Literal["title", "description", "transcript", "all"]
VECTOR_COLUMNS: dict[str, str] = {
    "title": "title_embedding",
    "description": "description_embedding",
    "transcript": "transcript_embedding",
}


@dataclass(frozen=True)
class RetrievedDocument:
    """A prompt-ready context snippet and its displayable source content."""

    text: str
    source: TextSource | None = None


class ContextRetriever(Protocol):
    def retrieve(self, question: str, top_k: int) -> list[RetrievedDocument]:
        """Return the most relevant context snippets for a question."""
        ...


class QueryEmbedder(Protocol):
    def embed_query(self, question: str) -> list[float]:
        """Return one normalized query embedding."""
        ...


@dataclass(frozen=True)
class RAGSettings:
    database_url: str = "dbname=lighthouse_rag_pages"
    top_k: int = 3
    max_context_chars: int = 12_000
    search_column: str = "search_text"
    index_name: str = "documents_search_text_bm25"
    keyword_count: int = 8
    keyword_max_new_tokens: int = 64

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> RAGSettings:
        values = os.environ if environ is None else environ
        search_column = _validate_identifier(
            values.get("RAG_SEARCH_COLUMN", "search_text"), "RAG_SEARCH_COLUMN"
        )
        index_name = _validate_identifier(
            values.get("RAG_INDEX_NAME", "documents_search_text_bm25"), "RAG_INDEX_NAME"
        )
        keyword_count = _positive_int(
            values.get("RAG_KEYWORD_COUNT", "8"), "RAG_KEYWORD_COUNT"
        )
        keyword_max_new_tokens = _positive_int(
            values.get("RAG_KEYWORD_MAX_NEW_TOKENS", "64"),
            "RAG_KEYWORD_MAX_NEW_TOKENS",
        )

        top_k = _positive_int(values.get("RAG_TOP_K", "3"), "RAG_TOP_K")
        max_context_chars = _positive_int(
            values.get("RAG_MAX_CONTEXT_CHARS", "12000"),
            "RAG_MAX_CONTEXT_CHARS",
        )
        database_url = values.get("RAG_DATABASE_URL", cls.database_url).strip()
        if not database_url:
            raise ValueError("RAG_DATABASE_URL must not be blank")
        return cls(
            database_url=database_url,
            top_k=top_k,
            max_context_chars=max_context_chars,
            search_column=search_column,
            index_name=index_name,
            keyword_count=keyword_count,
            keyword_max_new_tokens=keyword_max_new_tokens,
        )


def _positive_int(value: str, name: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if parsed < 1:
        raise ValueError(f"{name} must be a positive integer")
    return parsed


class E5QueryEmbedder:
    """Create query embeddings compatible with the stored E5 passage vectors."""

    def __init__(
        self,
        *,
        model_name: str = EMBEDDING_MODEL,
        device: str = "cpu",
        embedding_size: int = EMBEDDING_SIZE,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        if tokenizer is None or model is None:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)

        if tokenizer is None:
            raise RuntimeError(f"Failed to load tokenizer from {model_name!r}")
        if model is None:
            raise RuntimeError(f"Failed to load embedding model from {model_name!r}")

        self.tokenizer = tokenizer
        self.model = model
        self.embedding_size = embedding_size
        self.device = self._resolve_device(device)

        hidden_size = int(self.model.config.hidden_size)
        if hidden_size != embedding_size:
            raise ValueError(
                f"Expected {embedding_size}-dimensional embeddings from {model_name}, "
                f"but the model reports {hidden_size}"
            )

        tokenizer_limit = int(self.tokenizer.model_max_length)
        model_limit = int(self.model.config.max_position_embeddings)
        self.max_length = min(tokenizer_limit, model_limit)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _resolve_device(requested: str) -> torch.device:
        import torch

        if requested == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")

        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested, but it is unavailable")
        if device.type == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise ValueError("MPS was requested, but it is unavailable")
        return device

    def embed_query(self, question: str) -> list[float]:
        import torch
        import torch.nn.functional as F

        if not question.strip():
            raise ValueError("question must not be blank")

        tokenized = self.tokenizer(
            f"{QUERY_PREFIX}{question}",
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        model_inputs = {
            key: value.to(self.device)
            for key, value in tokenized.items()
            if key in {"input_ids", "attention_mask", "token_type_ids"}
        }
        attention_mask = model_inputs.get("attention_mask")
        if attention_mask is None:
            raise ValueError("The E5 tokenizer did not return an attention mask")

        with torch.inference_mode():
            outputs = self.model(**model_inputs)
            mask = attention_mask[..., None].bool()
            masked = outputs.last_hidden_state.masked_fill(~mask, 0.0)
            pooled = masked.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
            normalized = F.normalize(pooled, p=2, dim=1)

        embedding = normalized[0].to(device="cpu", dtype=torch.float32).tolist()
        if len(embedding) != self.embedding_size or not all(
            math.isfinite(value) for value in embedding
        ):
            raise RuntimeError("The E5 model produced an invalid query embedding")
        return embedding


ConnectionFactory = Callable[[str], Any]


class PostgresContextRetriever:
    """Retrieve documents from the local pgvector database."""

    def __init__(
        self,
        *,
        database_url: str,
        embedder: QueryEmbedder,
        search_field: SearchField = "all",
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if search_field not in {*VECTOR_COLUMNS, "all"}:
            raise ValueError(
                "search_field must be title, description, transcript, or all"
            )
        if not database_url.strip():
            raise ValueError("database_url must not be blank")

        self.database_url = database_url
        self.embedder = embedder
        self.search_field = search_field
        self.connection_factory = connection_factory or self._connect

    @staticmethod
    def _connect(database_url: str) -> Any:
        import psycopg

        return psycopg.connect(database_url)

    def retrieve(self, question: str, top_k: int) -> list[RetrievedDocument]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        embedding = self.embedder.embed_query(question)
        vector = "[" + ",".join(format(value, ".9g") for value in embedding) + "]"
        sql, parameters = self._query(vector=vector, top_k=top_k)

        with (
            self.connection_factory(self.database_url) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(sql, parameters)
            rows = cursor.fetchall()

        return self._format_rows(rows, top_k)

    @classmethod
    def _format_rows(
        cls, rows: Sequence[Sequence[Any]], top_k: int
    ) -> list[RetrievedDocument]:
        documents: list[RetrievedDocument] = []
        seen_ids: set[int] = set()
        for row in rows:
            document_id = int(row[0])
            if document_id in seen_ids:
                continue
            seen_ids.add(document_id)
            documents.append(
                RetrievedDocument(
                    text=cls._format_document(
                        collection=row[1],
                        title=row[2],
                        description=row[3],
                        transcript=row[4],
                    ),
                    source=cls._text_source(
                        collection=row[1],
                        title=row[2],
                        description=row[3],
                        transcript=row[4],
                    ),
                )
            )
            if len(documents) == top_k:
                break
        return documents

    def _query(self, *, vector: str, top_k: int) -> tuple[str, Sequence[object]]:
        if self.search_field != "all":
            vector_column = VECTOR_COLUMNS[self.search_field]
            sql = f"""
SELECT id, collection, title, description, transcript,
       {vector_column} <=> %s::vector AS distance
FROM public.documents
WHERE {vector_column} IS NOT NULL
ORDER BY {vector_column} <=> %s::vector
LIMIT %s
"""
            return sql, (vector, vector, top_k)

        candidates: list[str] = []
        parameters: list[object] = []
        for vector_column in VECTOR_COLUMNS.values():
            candidates.append(
                f"""(
SELECT id, collection, title, description, transcript,
       {vector_column} <=> %s::vector AS distance
FROM public.documents
WHERE {vector_column} IS NOT NULL
ORDER BY {vector_column} <=> %s::vector
LIMIT %s
)"""
            )
            parameters.extend((vector, vector, top_k))

        parameters.append(top_k)
        sql = f"""
WITH candidates AS (
    {" UNION ALL ".join(candidates)}
), best_matches AS (
    SELECT DISTINCT ON (id)
           id, collection, title, description, transcript, distance
    FROM candidates
    ORDER BY id, distance
)
SELECT id, collection, title, description, transcript, distance
FROM best_matches
ORDER BY distance
LIMIT %s
"""
        return sql, tuple(parameters)

    @staticmethod
    def _format_document(
        *,
        collection: str,
        title: str | None,
        description: str | None,
        transcript: str | None,
    ) -> str:
        sections = [f"Collection: {collection}"]
        if title and title.strip():
            sections.append(f"Title: {title.strip()}")
        if description and description.strip():
            sections.append(f"Description: {description.strip()}")
        if transcript and transcript.strip():
            sections.append(f"Transcript:\n{transcript.strip()}")
        return "\n".join(sections)

    @staticmethod
    def _text_source(
        *,
        collection: str,
        title: str | None,
        description: str | None,
        transcript: str | None,
    ) -> TextSource:
        """Keep the original source fields for display outside the model prompt."""
        clean_title = title.strip() if title and title.strip() else collection.strip()
        clean_description = (
            description.strip() if description and description.strip() else None
        )
        clean_transcript = (
            transcript.strip() if transcript and transcript.strip() else ""
        )
        return {
            "title": clean_title,
            "description": clean_description,
            "transcript": clean_transcript,
        }


_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_KEYWORD_PREFIX = re.compile(r"^\s*(?:search\s+)?keywords?\s*:\s*", re.IGNORECASE)
_LIST_PREFIX = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s*")


def parse_keywords(generation: str, max_keywords: int = 8) -> str:
    """Normalize common LLM list formats into pg_textsearch query text."""
    _validate_positive_int(max_keywords, "max_keywords")
    if not isinstance(generation, str) or not generation.strip():
        raise ValueError("The chatbot generated no keywords")

    text = generation.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1]).strip()

    candidates: list[str]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        parsed = parsed.get("keywords")
    if isinstance(parsed, list):
        candidates = [value for value in parsed if isinstance(value, str)]
    else:
        text = _KEYWORD_PREFIX.sub("", text)
        candidates = re.split(r"[,;|\n]+", text)

    keywords = []
    seen = set()
    for candidate in candidates:
        keyword = _LIST_PREFIX.sub("", candidate).strip().strip("\"'`[]()")
        keyword = _KEYWORD_PREFIX.sub("", keyword).strip()
        if not keyword:
            continue
        normalized = keyword.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        keywords.append(keyword)
        if len(keywords) == max_keywords:
            break

    if not keywords:
        raise ValueError("The chatbot generated no usable keywords")
    return " ".join(keywords)


def _validate_identifier(value: str, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must be a simple PostgreSQL identifier")
    return value


def _validate_prompt_template(template: str, name: str) -> str:
    if not isinstance(template, str) or "{query}" not in template:
        raise ValueError(f"{name} must be a string containing {{query}}")
    return template


def _validate_positive_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _generate(chatbot: Chatbot, prompt: str, max_new_tokens: int) -> str:
    generation, _ = chatbot.generate(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
    )
    if not isinstance(generation, str) or not generation.strip():
        raise ValueError("The chatbot generated an empty retrieval query")
    return generation.strip()


class KeywordRetriever:
    """Generate simple search terms with an LLM and rank documents with BM25."""

    def __init__(
        self,
        database_url: str,
        search_column: str = "search_text",
        index_name: str = "documents_search_text_bm25",
        keyword_count: int = 8,
        max_new_tokens: int = 64,
        prompt_template: str = DEFAULT_KEYWORD_PROMPT,
        *,
        chatbot: Chatbot,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError("database_url must not be blank")
        self.database_url = database_url
        self.search_column = _validate_identifier(search_column, "search_column")
        self.index_name = _validate_identifier(index_name, "index_name")
        self.keyword_count = _validate_positive_int(keyword_count, "keyword_count")
        self.max_new_tokens = _validate_positive_int(max_new_tokens, "max_new_tokens")
        self.prompt_template = _validate_prompt_template(
            prompt_template,
            "prompt_template",
        )
        self.chatbot = chatbot
        self.connection_factory = (
            connection_factory or PostgresContextRetriever._connect
        )

    def generate_keywords(self, query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")
        prompt = self.prompt_template.format(
            query=query,
            keyword_count=self.keyword_count,
        )
        generation = _generate(self.chatbot, prompt, self.max_new_tokens)
        return parse_keywords(generation, self.keyword_count)

    def retrieve(self, question: str, top_k: int) -> list[RetrievedDocument]:
        _validate_positive_int(top_k, "top_k")
        keywords = self.generate_keywords(question)
        sql, parameters = self._query(keywords, top_k)

        with (
            self.connection_factory(self.database_url) as connection,
            connection.cursor() as cursor,
        ):
            cursor.execute(sql, parameters)
            rows = cursor.fetchall()
        return PostgresContextRetriever._format_rows(rows, top_k)

    def _query(self, keywords: str, top_k: int) -> tuple[str, Sequence[object]]:
        # Identifiers are validated before interpolation. Query text remains a
        # bound value so generated content can never alter the SQL statement.
        score = f"{self.search_column} <@> to_bm25query(%s, '{self.index_name}')"
        return (
            f"""
SELECT id, collection, title, description, transcript,
       {score} AS score
FROM public.documents
ORDER BY {score}
LIMIT %s
""",
            (keywords, keywords, top_k),
        )


class RAGChatbot(Chatbot):
    """Add retrieved context to a question before delegating to Bedrock."""

    def __init__(
        self,
        id: str,
        chatbot: BedrockChatbot,
        retriever: ContextRetriever,
        top_k: int = 3,
        max_context_chars: int = 12_000,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if max_context_chars < 1:
            raise ValueError("max_context_chars must be at least 1")

        super().__init__(id=id)
        self.chatbot = chatbot
        self.retriever = retriever
        self.top_k = top_k
        self.max_context_chars = max_context_chars

    @staticmethod
    def _truncate(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        marker = "\n[truncated]"
        if limit <= len(marker):
            return text[:limit]
        return text[: limit - len(marker)].rstrip() + marker

    def _bounded_documents(
        self, documents: list[RetrievedDocument]
    ) -> list[RetrievedDocument]:
        bounded: list[RetrievedDocument] = []
        remaining = self.max_context_chars
        for index, document in enumerate(documents):
            documents_left = len(documents) - index
            allowance = remaining // documents_left
            text = self._truncate(document.text.strip(), allowance)
            bounded.append(RetrievedDocument(text=text, source=document.source))
            remaining -= len(text)
        return bounded

    def _augment_prompt(
        self,
        question: str,
        documents: list[RetrievedDocument],
        answer_context: str | None = None,
    ) -> str:
        bounded_documents = self._bounded_documents(documents)
        # Match evaluation/rag's p1 prompt and c1 retrieved-item templates.
        context = "\n".join(
            f"<item>\n{document.text}\n</item>" for document in bounded_documents
        )
        instruction = "Use the provided texts to answer the question."
        if answer_context:
            instruction = "Use the provided texts and context to answer the question."
        return (
            f"{instruction}\n\n"
            f"Texts: \n\n{context}\n\n"
            + (f"{answer_context.strip()}\n\n" if answer_context else "")
            + f"Now, answer the following:\n\n{question}"
        )

    def _prepare_generation(
        self,
        question: str,
        answer_context: str | None,
        context: list[ConversationTurn] | None = None,
    ) -> tuple[str, list[ChatbotSource]]:
        history = recent_context(context)
        # Resolve follow-ups using chat history, keeping experience examples out of search.
        documents = self.retriever.retrieve(
            conversation_prompt(question, history), self.top_k
        )
        answer_context = "\n\n".join(
            section for section in (format_context(history), answer_context) if section
        )
        return self._augment_prompt(question, documents, answer_context), [
            document.source for document in documents if document.source is not None
        ]

    def generate(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        *,
        answer_context: str | None = None,
        context: list[ConversationTurn] | None = None,
    ) -> tuple[str, list[ChatbotSource]]:
        augmented_prompt, sources = self._prepare_generation(prompt, answer_context, context)
        response, _ = self.chatbot.generate(
            prompt=augmented_prompt,
            max_new_tokens=max_new_tokens,
        )
        return response, sources

    def generate_with_confidence(
        self,
        prompt: str,
        max_new_tokens: int | None = None,
        *,
        answer_context: str | None = None,
        context: list[ConversationTurn] | None = None,
    ) -> tuple[str, list[ChatbotSource], float]:
        """Return grounded text, sources, and answer-token confidence for SGC."""
        augmented_prompt, sources = self._prepare_generation(prompt, answer_context, context)
        response, confidence = self.chatbot.generate_with_confidence(
            prompt=augmented_prompt,
            max_new_tokens=max_new_tokens,
        )
        return response, sources, confidence
