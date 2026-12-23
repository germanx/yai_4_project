import json

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def embed_passages(model, texts):
    """Эмбеддинги документов через multilingual-e5: префикс 'passage: '."""
    inputs = ["passage: " + t for t in texts]
    return model.encode(inputs, normalize_embeddings=True, batch_size=64)


if __name__ == "__main__":
    # Загрузка и подготовка корпуса
    with open("rag-data/corpus.json", encoding="utf-8") as f:
        corpus = json.load(f)

    texts = [c["text"] for c in corpus]

    # Определение device под вашу систему
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Используем устройство: {device}")

    # Подготовка модели, обработка текстов и сохранение эмбеддингов
    e5 = SentenceTransformer(
        "intfloat/multilingual-e5-base",
        device=device,
    )
    corpus_vecs = np.ascontiguousarray(
        embed_passages(e5, texts),
        dtype="float32",
    )

    np.save("rag-data/vecs.npy", corpus_vecs)

    print(f"Чанков: {len(texts)}, эмбеддинги: {corpus_vecs.shape}")
    