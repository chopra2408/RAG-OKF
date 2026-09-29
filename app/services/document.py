import pymupdf4llm
import pymupdf
from langchain_text_splitters import MarkdownTextSplitter
from langchain_core.documents import Document
import os
import fitz  # PyMuPDF
from app.services.vision_service import extract_text_from_image

def process_pdf(file_path: str):
    """Parses a PDF into Markdown (preserving tables) and splits it into chunks."""
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    print(f"Extracting markdown from {file_path} (This preserves tables)...")
    
    # 1. Convert the entire PDF to a single Markdown string
    # This automatically detects tables and formats them properly!
    md_text = pymupdf4llm.to_markdown(file_path)
    
    # 2. Chunk the documents using a Markdown-aware splitter
    # This tries to avoid breaking tables or sections in half
    text_splitter = MarkdownTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
    )
    
    # Split the markdown string into chunks
    texts = text_splitter.split_text(md_text)
    
    # 3. Convert back to LangChain Document objects so Pinecone can ingest them
    chunks = []
    for i, text in enumerate(texts):
        doc = Document(
            page_content=text,
            metadata={
                "source": file_path,
                "document_name": os.path.basename(file_path), # <--- ADD THIS!
                "chunk_id": i,
                "type": "markdown_text"
            }
        )
        chunks.append(doc)
    
    print(f"Split document into {len(chunks)} Markdown chunks.")
    if chunks:
        print("\n--- SAMPLE MARKDOWN CHUNK ---")
        print(chunks[0].page_content[:300]) # Look at how clean this is!
        print("-----------------------------\n")
        
    return chunks

def process_images_from_pdf(file_path: str):
    print(f"Scanning {file_path} for visual elements...")
    doc = pymupdf.open(file_path)
    image_chunks = []
    
    api_broken = False 
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        
        # --- THE SMART CHECK ---
        # 1. Look for embedded images (JPGs/PNGs)
        has_images = len(page.get_images()) > 0
        # 2. Look for vector drawings (Charts/Graphs/Shapes)
        has_drawings = len(page.get_drawings()) > 0
        # 3. Check if it's a scanned page (Less than 50 characters of text)
        is_scanned = len(page.get_text().strip()) < 50
        
        # If the page is just standard text, skip it!
        if not (has_images or has_drawings or is_scanned):
            print(f"⏩ Page {page_num + 1} is purely text. Skipping Vision processing.")
            continue
            
        # -----------------------
        
        print(f"📸 Visuals found on page {page_num + 1}. Rendering image...")
        
        pix = page.get_pixmap(dpi=150)
        image_bytes = pix.tobytes("png")
        
        description, method = extract_text_from_image(image_bytes, force_ocr=api_broken)
        
        if method == "local_ocr" and not api_broken:
            print("⚠️ API Failure Detected! Switching to 100% OCR for the rest of this document.")
            api_broken = True
            
        if method != "failed" and "DECORATIVE_IMAGE_IGNORE" not in description:
            img_doc = Document(
                page_content=f"[FULL PAGE VISUAL SUMMARY - PAGE {page_num + 1}]:\n{description}",
                metadata={
                    "source": file_path,
                    "document_name": os.path.basename(file_path), # <--- ADD THIS!
                    "page": page_num + 1,
                    "type": "page_screenshot",
                    "extraction_method": method
                }
            )
            image_chunks.append(img_doc)

                
    print(f"Generated {len(image_chunks)} visual page summaries.")
    return image_chunks