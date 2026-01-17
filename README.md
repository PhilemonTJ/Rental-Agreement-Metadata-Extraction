# Rental Agreement Metadata Extraction (AI/ML)

## 1. Project Overview
The **Rental Agreement Metadata Extractor** is an AI-powered tool designed to automatically extract key metadata from legal agreements, irrespective of formatting or template.  

### Extracted Fields
- **Agreement Value**
- **Agreement Start & End Dates**
- **Renewal Notice (Days)**
- **Party One & Party Two**

This system is **template-agnostic** and capable of understanding varied sentence structures using semantic embeddings instead of rule-based methods.

---

## 2. Project Status
| Component | Status |
|-----------|--------|
| Text Extraction Layer (.docx, .png via Tesseract OCR) | ✅ Complete |
| Core Logic (Semantic Sentence Embeddings) | ✅ Complete |
| Evaluation Pipeline (Per-Field Recall) | ✅ Complete |
| RESTful API | ⚠️ Pending (currently a local Python CLI) |

---

## 3. Approach: Semantic Retrieval
The system strictly avoids rule-based or RegEx-oriented extraction. Instead, it leverages **semantic sentence embeddings** using `all-MiniLM-L6-v2`.  

### Benefits
- **Template Agnosticism:** Handles different sentence structures like "The contract commences on..." and "Effective date is..."  
- **Context Awareness:** Captures the semantic meaning of sentences.  
- **Efficiency:** Converts sentences to high-dimensional vectors and uses **cosine similarity** for fast matching.

---

## 4. System Architecture
1. **Normalization:** Convert documents to plain text and split into logical sentences.  
2. **Knowledge Encoding:** `model_train.py` builds a vector-based **Knowledge Base** from training metadata.  
3. **Semantic Search:** For each document, cosine similarity is computed between sentences and target metadata. The highest-scoring match is returned.

---

## 5. Setup and Execution

### Prerequisites
- Python 3.x  
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) installed on the host OS

### Installation
```bash
pip install pytesseract pillow python-docx pandas sentence-transformers torch
```
## Running the System

### Initialize Embeddings
```bash
python model_train.py
```

### Evaluate Performance
```bash
python evaluate.py
```
## 6. Evaluation Metric

The system calculates **Recall** for each metadata field:

$$Recall = \frac{\text{True Matches}}{\text{True Matches} + \text{False Matches}}$$


A **Hit** is determined based on a similarity threshold per field:

| Field                     | Threshold |
|----------------------------|-----------|
| Agreement Value            | 0.25      |
| Agreement Start Date       | 0.55      |
| Agreement End Date         | 0.55      |
| Renewal Notice (Days)      | 0.30      |
| Party One                  | 0.40      |
| Party Two                  | 0.40      |

---

## 7. Project Files

- **`extractor.py`** → Text extraction functions for `.docx` and images  
- **`utils.py`** → Semantic search, normalization, and utility functions  
- **`model_train.py`** → Builds Knowledge Base and embeddings from training data  
- **`evaluate.py`** → Evaluates the system on test data using semantic similarity  
- **`data/`** → Training (`train.csv`) and testing (`test.csv`) datasets  

---

## 8. Future Work

- Implement a **RESTful API** for remote extraction  
- Support additional formats like **PDF** or scanned images  
- Enhance semantic understanding for complex clauses  

---

## 9. References

- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)  
- [Sentence Transformers](https://www.sbert.net/)  
- Model: `all-MiniLM-L6-v2`  



