"""Embeddings E5 multilingues via Transformers/PyTorch, sans sentence-transformers ni scikit-learn."""
from functools import lru_cache

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .config import EMBEDDING_MODEL, PASSAGE_PREFIX, QUERY_PREFIX

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_model():
    """Charge une seule fois le tokenizer et le modèle E5."""
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = AutoModel.from_pretrained(EMBEDDING_MODEL)
    model.to(_DEVICE)
    model.eval()
    return tokenizer, model


def _mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


def _encode(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    if not texts:
        return []
    tokenizer, model = get_model()
    all_vectors = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(
                batch, padding=True, truncation=True, max_length=512,
                return_tensors="pt"
            )
            encoded = {key: value.to(_DEVICE) for key, value in encoded.items()}
            output = model(**encoded)
            pooled = _mean_pool(output.last_hidden_state, encoded["attention_mask"])
            pooled = F.normalize(pooled, p=2, dim=1)
            all_vectors.extend(pooled.cpu().tolist())
    return all_vectors


def embed_passages(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Vectorise les passages avec le préfixe requis par E5."""
    return _encode([PASSAGE_PREFIX + text for text in texts], batch_size=batch_size)


def embed_query(question: str) -> list[float]:
    """Vectorise une question avec le préfixe requis par E5."""
    vectors = _encode([QUERY_PREFIX + question], batch_size=1)
    return vectors[0]


def embedding_dimension() -> int:
    """Dimension des embeddings du modèle."""
    return int(get_model()[1].config.hidden_size)
