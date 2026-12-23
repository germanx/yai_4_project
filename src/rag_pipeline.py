import asyncio
import json
from pathlib import Path
from typing import Any, Protocol, TypedDict

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from src.llm_client import LLMClient


SYSTEM_PROMPT = (
    "Ответь на вопрос только по переданным источникам. "
    "Если в них нет ответа, сообщи об этом."
)
USER_PROMPT_TEMPLATE = "Источники:\n{context}\n\nВопрос: {question}"


class EmbeddingModel(Protocol):
    def encode(
        self,
        sentences: list[str],
        *,
        normalize_embeddings: bool,
    ) -> Any: ...


class RAGSource(TypedDict):
    text: str
    score: float


class RAGAnswer(TypedDict):
    answer: str
    sources: list[RAGSource]


async def initialize_rag_collection(
    qdrant_client: AsyncQdrantClient,
    collection_name: str,
    corpus_path: Path,
    vectors_path: Path,
) -> None:
    if await qdrant_client.collection_exists(collection_name):
        return

    with corpus_path.open(encoding="utf-8") as file:
        corpus = json.load(file)
    vectors = np.load(vectors_path)

    if len(corpus) != len(vectors):
        raise ValueError(
            "Число текстов и эмбеддингов не совпадает"
        )

    await qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vectors.shape[1],
            distance=models.Distance.COSINE,
        ),
    )
    await qdrant_client.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=index,
                vector=vector.tolist(),
                payload={"text": document["text"]},
            )
            for index, (document, vector) in enumerate(zip(corpus, vectors))
        ],
    )


class RAGPipeline:
    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        embedding_model: EmbeddingModel,
        llm_client: LLMClient,
        collection_name: str,
        model_name: str,
        top_k: int = 3,
    ) -> None:
        self._qdrant_client = qdrant_client
        self._embedding_model = embedding_model
        self._llm_client = llm_client
        self._collection_name = collection_name
        self._model_name = model_name
        self._top_k = top_k

    async def answer(self, question: str) -> RAGAnswer:
        vectors = await asyncio.to_thread(
            self._embedding_model.encode,
            [f"query: {question}"],
            normalize_embeddings=True,
        )
        query_vector = vectors[0].tolist()

        result = await self._qdrant_client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=self._top_k,
            with_payload=True,
        )
        sources: list[RAGSource] = [
            {
                "text": str(point.payload["text"]),
                "score": float(point.score),
            }
            for point in result.points
            if point.payload and "text" in point.payload
        ]

        context = "\n\n".join(source["text"] for source in sources)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )
        response = await self._llm_client.create_chat_completion(
            model=self._model_name,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.0,
        )
        answer = response.choices[0].message.content or ""

        return {"answer": answer, "sources": sources}