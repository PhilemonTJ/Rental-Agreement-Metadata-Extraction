import os
import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer

print("[TRAIN] Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

os.makedirs("artifacts", exist_ok=True)

train_df = pd.read_csv("data/train.csv")

FIELDS = [
    "Agreement Value",
    "Agreement Start Date",
    "Agreement End Date",
    "Renewal Notice (Days)",
    "Party One",
    "Party Two"
]

knowledge_base = {}

print("[TRAIN] Encoding training metadata...")
for field in FIELDS:
    values = train_df[field].dropna().astype(str).unique().tolist()
    embeddings = model.encode(values)
    knowledge_base[field] = {
        "values": values,
        "embeddings": embeddings
    }

with open("artifacts/field_knowledge.pkl", "wb") as f:
    pickle.dump(knowledge_base, f)

print("[TRAIN] Training complete. Knowledge base saved.")
