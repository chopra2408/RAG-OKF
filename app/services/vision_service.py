import base64
import io
import pytesseract
from PIL import Image
from langchain_core.messages import HumanMessage
from app.services.llm_factory import get_vision_llm

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def extract_text_from_image(image_bytes: bytes, force_ocr: bool = False) -> tuple[str, str]:
    """
    Tries to describe an image using a Vision LLM. 
    If force_ocr is True, or if the API fails, it falls back to Tesseract OCR.
    """
    
    # Only try the API if the circuit breaker hasn't been tripped!
    if not force_ocr:
        try:
            vision_llm = get_vision_llm()
            
            encoded_image = base64.b64encode(image_bytes).decode('utf-8')
            prompt = """
            Analyze this full page from a document. 
            Focus ONLY on describing the charts, graphs, geometric figures, and diagrams you see.
            Do NOT just read the standard paragraph text. 
            If the page is just plain text with no diagrams/charts, reply with exactly: 'DECORATIVE_IMAGE_IGNORE'.
            """
            
            message = HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}}
                ]
            )
            
            response = vision_llm.invoke([message])
            return response.content, "vision_llm"
            
        except Exception as e:
            # We only print this HUGE error once now!
            print(f"\n❌ Vision API failed: {e}")
            print("⚡ Tripping circuit breaker. Falling back to local OCR...")
            # We don't return here. We just let the code fall down to the OCR block below!

    # --- LOCAL OCR BLOCK ---
    try:
        img_pil = Image.open(io.BytesIO(image_bytes))
        ocr_text = pytesseract.image_to_string(img_pil).strip()
        
        if ocr_text:
            return f"OCR Extracted Text: {ocr_text}", "local_ocr"
        else:
            return "", "failed"
            
    except Exception as ocr_e:
        print(f"Local OCR also failed: {ocr_e}")
        return "", "failed"