import os, io
import pdfplumber
from pdf2image import convert_from_path
from PIL import Image
import pytesseract
from tqdm import tqdm

# --- Folder setup ---
DATA_DIR = "D:\other\Seceon-Bot\data"
OUT_DIR = "processed"
os.makedirs(OUT_DIR, exist_ok=True)

# --- Paths (edit these two as per your system) ---

# 1️⃣ Path to your local Poppler "bin" folder
# If you extracted Poppler to: C:\poppler
# then use:
POPPLER_PATH = r"C:\poppler\poppler-25.07.0\Library\bin"

# OR, if you extracted it inside your project folder:
# POPPLER_PATH = r"C:\Users\sushm\Desktop\Seceon Bot\poppler\Library\bin"

# 2️⃣ Path to your Tesseract installation
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# --- OCR extraction logic ---
def extract_text(pdf_path, out_txt_path):
    text = ""
    # Step 1: Try normal text extraction
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text += page_text

    if text.strip():
        print(f"✅ Text extracted directly from {os.path.basename(pdf_path)}")
        with open(out_txt_path, "w", encoding="utf-8") as f:
            f.write(text)
        return True

    # Step 2: Fallback to OCR if no text found
    print(f"⚠️  No text found in {os.path.basename(pdf_path)} → running OCR ...")
    images = convert_from_path(pdf_path, dpi=200, poppler_path=POPPLER_PATH)
    ocr_text = ""
    for i, img in enumerate(tqdm(images, desc="OCR pages")):
        ocr_text += f"\n--- PAGE {i+1} ---\n"
        ocr_text += pytesseract.image_to_string(img)

    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(ocr_text)
    print(f"✅ OCR completed for {os.path.basename(pdf_path)}")
    return True


# --- Main driver ---
def main():
    pdfs = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    if not pdfs:
        print("No PDFs found in data/ folder.")
        return

    for pdf in pdfs:
        pdf_path = os.path.join(DATA_DIR, pdf)
        out_txt_path = os.path.join(OUT_DIR, pdf.rsplit(".", 1)[0] + ".txt")
        extract_text(pdf_path, out_txt_path)


if __name__ == "__main__":
    main()
