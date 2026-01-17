import re
import torch
from sentence_transformers import SentenceTransformer, util

print("[UTILS] Initializing sentence embedding model...")
EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def normalize_text(text: str) -> str:
    print("[UTILS] Normalizing extracted text...")
    return " ".join(text.replace("\n", " ").split())

def split_sentences(text: str):
    print("[UTILS] Split the sentences...")
    return [s.strip() for s in text.split(".") if len(s.strip()) > 5]


def semantic_span_match(document_text: str, target_value: str) -> str:
    print(f"[UTILS] Semantic matching for value → {target_value}")
    sentences = document_text.split(".")
    sentence_embeddings = EMBED_MODEL.encode(sentences, convert_to_tensor=True)
    value_embedding = EMBED_MODEL.encode(target_value, convert_to_tensor=True)

    scores = util.cos_sim(value_embedding, sentence_embeddings)[0]
    best_idx = int(torch.argmax(scores))

    print(f"[UTILS] Best similarity score: {scores[best_idx]:.4f}")
    print(f"[UTILS] Matched sentence: {sentences[best_idx][:120]}...")
    return sentences[best_idx]

def semantic_search(sentences: list, target_value: str):
    """
    Finds the most semantically similar sentence for a given target value.
    Accepts pre-split sentences (list[str]).
    Returns: (best_sentence, similarity_score)
    """
    print(f"[UTILS] Semantic matching for value → {target_value}")

    if not sentences or not target_value:
        return None, 0.0

    sentence_embeddings = EMBED_MODEL.encode(sentences, convert_to_tensor=True)
    value_embedding = EMBED_MODEL.encode(target_value, convert_to_tensor=True)

    scores = util.cos_sim(value_embedding, sentence_embeddings)[0]
    best_idx = int(torch.argmax(scores))
    best_score = float(scores[best_idx])

    print(f"[UTILS] Best similarity score: {best_score:.4f}")
    print(f"[UTILS] Matched sentence: {sentences[best_idx][:120]}...")

    return sentences[best_idx], best_score

def normalize_for_eval(value: str) -> str:
    if not value:
        return ""

    value = str(value).strip().lower()

    for ch in [",", "/-", "₹", "$"]:
        value = value.replace(ch, "")

    value = " ".join(value.split())

    date_match = re.match(r"(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})", value)
    if date_match:
        day, month, year = date_match.groups()
        if len(year) == 2:
            year = "20" + year
        value = f"{year.zfill(4)}{month.zfill(2)}{day.zfill(2)}"

    value = re.sub(r"[^a-z0-9 ]", "", value)
    return value

def extract_numbers(text: str):
    print("[UTILS] Extracting number...")
    return re.findall(r"\d+", text)