import os
import pandas as pd
from extractor import extract_text_docx, extract_text_image
from utils import normalize_text, split_sentences, semantic_search

THRESHOLDS = {
    "Agreement Value": 0.25,
    "Agreement Start Date": 0.55,
    "Agreement End Date": 0.55,
    "Renewal Notice (Days)": 0.30,
    "Party One": 0.40,
    "Party Two": 0.40,
}

test_df = pd.read_csv("data/test.csv")

FIELDS = list(THRESHOLDS.keys())
scores = {f: {"hit": 0, "total": 0} for f in FIELDS}

print("[EVAL] Starting semantic-only evaluation...")

for _, row in test_df.iterrows():
    file_id = row["File Name"]
    print(f"\n[EVAL] Processing file → {file_id}")

    path_img = f"data/test/{file_id}.png"
    path_docx = f"data/test/{file_id}.docx"

    if os.path.exists(path_img):
        raw_text = extract_text_image(path_img)
    else:
        raw_text = extract_text_docx(path_docx)

    text = normalize_text(raw_text)
    sentences = split_sentences(text)

    for field in FIELDS:
        gt = str(row[field])
        best_sentence, sim = semantic_search(sentences, gt)

        scores[field]["total"] += 1
        hit = sim >= THRESHOLDS[field]

        if hit:
            scores[field]["hit"] += 1

        print(f"[EVAL] {field} → {'HIT' if hit else 'MISS'}")
        print(f"       GT: {gt}")
        print(f"       PR: {best_sentence}")
        print(f"       SIM: {sim:.4f}")

print("\n[EVAL] Final Recall Scores:")
for field in FIELDS:
    h = scores[field]["hit"]
    t = scores[field]["total"]
    print(f"{field}: Recall = {h/t:.4f} ({h}/{t})")

print("\n[EVAL] Evaluation completed.")
