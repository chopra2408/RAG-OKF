import os
import pymupdf  # (formerly fitz)
import pymupdf4llm
from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.documents import Document

# New Parsers 
import pandas as pd
import docx
from app.services.vision_service import extract_text_from_image

# ==========================================
# 1. THE UNIVERSAL TEXT EXTRACTOR
# ==========================================
def process_document(file_path: str):
    """Routes the file to the correct parser, extracts Markdown, and chunks it."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = os.path.basename(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    print(f"--- PARSING {filename} [{ext}] ---")
    
    md_text = ""

    # ROUTE 1: PDFs
    if ext == ".pdf":
        md_text = pymupdf4llm.to_markdown(file_path)
        
    # ROUTE 2: EXCEL & CSV (Transforms Grids into Markdown Tables!)
    elif ext in [".xlsx", ".csv"]:
        try:
            if ext == ".xlsx":
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
            
            # ⚡ THE SMART DATA ROUTER ⚡
            if len(df) <= 100:
                # Small table -> Standard RAG
                md_text = df.to_markdown(index=False)
                print(f"Successfully converted small spreadsheet {filename} to Markdown tables.")
            else:
                # Massive table -> SQL Agent Route
                print(f"Large dataset detected ({len(df)} rows). Routing to SQL Database...")
                
                # Sanitize the filename to make a valid SQL table name
                import re
                table_name = re.sub(r'\W+', '_', filename.lower()).strip('_')
                
                # Save to our memory.db
                import sqlite3
                conn = sqlite3.connect("memory.db")
                df.to_sql(table_name, conn, if_exists="replace", index=False)
                conn.close()
                
                # Create a "Pointer" for the Vector DB so the LLM knows it exists!
                columns = ", ".join(df.columns.tolist())
                md_text = f"DATASET ALERT: The document '{filename}' is a massive dataset containing {len(df)} rows. It is stored in the SQL database under the table name `{table_name}`. The columns are: [{columns}]. Do NOT guess answers about this file. You must use the SQL Tool to aggregate data from `{table_name}`."
                
        except Exception as e:
            print(f"Error parsing spreadsheet: {e}")
            
    # ROUTE 3: MICROSOFT WORD (.docx)
    elif ext == ".docx":
        try:
            doc = docx.Document(file_path)
            paragraphs = []
            for para in doc.paragraphs:
                # Basic header detection for Markdown
                if para.style.name.startswith('Heading'):
                    level = para.style.name.replace('Heading ', '')
                    paragraphs.append(f"{'#' * int(level)} {para.text}")
                else:
                    paragraphs.append(para.text)
            md_text = "\n\n".join(paragraphs)
            print(f"Successfully extracted Word document {filename}.")
        except Exception as e:
            print(f"Error parsing word document: {e}")

    # ROUTE 4: PLAIN TEXT / MARKDOWN
    elif ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8") as f:
            md_text = f.read()

    else:
        print(f"Unsupported text format: {ext}. Skipping text extraction.")
        return []

    # --- CHUNKING ---
    text_splitter = MarkdownTextSplitter(chunk_size=1200, chunk_overlap=200)
    texts = text_splitter.split_text(md_text)
    
    chunks = []
    for i, text in enumerate(texts):
        doc = Document(
            page_content=text,
            metadata={
                "source": file_path,
                "document_name": filename,
                "chunk_id": i,
                "type": "markdown_text"
            }
        )
        chunks.append(doc)
    
    print(f"Split {filename} into {len(chunks)} Markdown chunks.")
    return chunks

# ==========================================
# 2. THE UNIVERSAL VISION EXTRACTOR
# ==========================================
def process_images(file_path: str):
    """Handles visual data. PDFs are scanned page-by-page. Raw images are processed directly."""
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    image_chunks = []
    api_broken = False 
    
    # ROUTE A: PDF Image Scanner (Our existing smart filter)
    if ext == ".pdf":
        print(f"Scanning PDF {filename} for visual elements...")
        doc = pymupdf.open(file_path)
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            has_images = len(page.get_images()) > 0
            has_drawings = len(page.get_drawings()) > 0
            is_scanned = len(page.get_text().strip()) < 50
            
            if not (has_images or has_drawings or is_scanned):
                continue
                
            print(f"📸 Visuals found on page {page_num + 1}. Rendering image...")
            pix = page.get_pixmap(dpi=150)
            image_bytes = pix.tobytes("png")
            
            description, method = extract_text_from_image(image_bytes, force_ocr=api_broken)
            if method == "local_ocr" and not api_broken:
                api_broken = True
                
            if method != "failed" and "DECORATIVE_IMAGE_IGNORE" not in description:
                img_doc = Document(
                    page_content=f"[VISUAL SUMMARY - PAGE {page_num + 1}]:\n{description}",
                    metadata={"source": file_path, "document_name": filename, "page": page_num + 1, "type": "page_screenshot", "extraction_method": method}
                )
                image_chunks.append(img_doc)

    # ROUTE B: RAW IMAGES (If the user uploads a direct .png, .jpg, etc.)
    elif ext in [".png", ".jpg", ".jpeg"]:
        print(f"Processing raw image file {filename}...")
        with open(file_path, "rb") as f:
            image_bytes = f.read()
            
        description, method = extract_text_from_image(image_bytes, force_ocr=api_broken)
        if method != "failed" and "DECORATIVE_IMAGE_IGNORE" not in description:
            img_doc = Document(
                page_content=f"[RAW IMAGE DATA]:\n{description}",
                metadata={"source": file_path, "document_name": filename, "page": 1, "type": "raw_image", "extraction_method": method}
            )
            image_chunks.append(img_doc)
            
    return image_chunks