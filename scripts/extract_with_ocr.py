import os
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from tqdm import tqdm
import io

DATA_DIR = "data"
OUT_DIR = "processed"
os.makedirs(OUT_DIR, exist_ok=True)

# Update path to your tesseract.exe
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

def extract_text_with_ocr(pdf_path, out_txt_path):
    doc = fitz.open(pdf_path)
    print(f"OCR extracting: {os.path.basename(pdf_path)} ({len(doc)} pages)")
    full_text = ""

    for page_num in tqdm(range(len(doc)), desc="Pages"):
        page = doc.load_page(page_num)
        text = page.get_text("text")  # normal text extraction
        if not text.strip():
            # fallback to OCR if page has no text
            pix = page.get_pixmap(dpi=300)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            text = pytesseract.image_to_string(img)
        full_text += f"\n--- PAGE {page_num + 1} ---\n{text}"

    with open(out_txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)
    print(f"✅ Saved OCR text to {out_txt_path}")

def main():
    pdf_files = [f for f in os.listdir(DATA_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print("No PDF files found in data/.")
        return

    for pdf in pdf_files:
        pdf_path = os.path.join(DATA_DIR, pdf)
        out_txt_path = os.path.join(OUT_DIR, pdf.rsplit(".", 1)[0] + ".txt")
        extract_text_with_ocr(pdf_path, out_txt_path)

if __name__ == "__main__":
    main()
