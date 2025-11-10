# scripts/prepare_chunks_verbose.py
import os
import json
import sys
from tqdm import tqdm

# optional PDF extraction (uses pypdf)
try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None

PROCESSED_DIR = "processed"
DATA_DIR = "data"
OUT_PATH = os.path.join(PROCESSED_DIR, "chunks.json")

CHUNK_SIZE = 800
OVERLAP = 100

def ensure_dirs():
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)
        print(f"Created directory: {PROCESSED_DIR}")

def extract_pdf_to_txt(pdf_path, out_txt_path):
    if PdfReader is None:
        print("pypdf not installed. Please run: pip install pypdf")
        return False
    try:
        reader = PdfReader(pdf_path)
        pages = [p.extract_text() or "" for p in reader.pages]
        text = "\n".join(pages).strip()
        if not text:
            print(f"[OCR-NEEDED] No text found in {pdf_path} (likely scanned PDF).")
            return False
        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Extracted PDF -> {out_txt_path} (chars: {len(text)})")
        return True
    except Exception as e:
        print(f"Error extracting {pdf_path}: {e}")
        return False

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    text = text.strip()
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def collect_txt_files():
    txt_files = []
    for fname in os.listdir(PROCESSED_DIR):
        if fname.lower().endswith(".txt"):
            txt_files.append(os.path.join(PROCESSED_DIR, fname))
    if not txt_files:
        print("No .txt files found in processed/. Attempting to extract from PDFs in data/ ...")
        if not os.path.exists(DATA_DIR):
            print("No data/ directory found. Please put your PDFs in the data/ folder.")
            return []
        for fname in os.listdir(DATA_DIR):
            if fname.lower().endswith(".pdf"):
                pdf_path = os.path.join(DATA_DIR, fname)
                out_txt = os.path.join(PROCESSED_DIR, fname.rsplit(".",1)[0] + ".txt")
                ok = extract_pdf_to_txt(pdf_path, out_txt)
                if ok:
                    txt_files.append(out_txt)
        if not txt_files:
            print("No text could be extracted from PDFs. Check if PDFs are scanned images (OCR needed).")
    return txt_files

def main():
    ensure_dirs()
    txt_files = collect_txt_files()
    if not txt_files:
        print("No text files available for chunking. Exiting.")
        sys.exit(1)

    all_chunks = []
    doc_id = 1
    for tpath in txt_files:
        try:
            with open(tpath, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception as e:
            print(f"Failed to read {tpath}: {e}")
            continue
        text_clean = " ".join(text.split()).strip()
        print(f"Processing {os.path.basename(tpath)} — chars: {len(text_clean)}")
        chunks = chunk_text(text_clean)
        print(f" -> Generated {len(chunks)} chunks")
        for i, c in enumerate(chunks):
            all_chunks.append({
                "id": f"doc{doc_id}_chunk{i+1}",
                "text": c,
                "meta": {"source": os.path.basename(tpath), "chunk_no": i+1}
            })
        doc_id += 1

    if not all_chunks:
        print("No chunks were created (text maybe empty).")
        sys.exit(1)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved {len(all_chunks)} chunks to {OUT_PATH}")

if __name__ == "__main__":
    main()
