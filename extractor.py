import pytesseract
from PIL import Image
from docx import Document

print("[EXTRACTOR] Extractor ready for use.")


def extract_text_docx(path):
    print(f"[EXTRACTOR] Reading DOCX file → {path}")
    doc = Document(path)
    text = "\n".join(p.text for p in doc.paragraphs)
    print(f"[EXTRACTOR] Extracted {len(text.split('.'))} sentences from DOCX")
    return text


def extract_text_image(path):
    print(f"[EXTRACTOR] OCR processing image → {path}")
    text = pytesseract.image_to_string(Image.open(path))
    print(f"[EXTRACTOR] Extracted {len(text.split('.'))} sentences from Image")
    return text
