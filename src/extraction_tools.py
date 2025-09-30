
import io
import logging
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
# Document processing imports
import fitz  # PyMuPDF for PDF processing
from PIL import Image
import pytesseract
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

pytesseract.pytesseract.tesseract_cmd = r"/usr/bin/tesseract"

class DocumentProcessor:
    """Handles document processing with various file types and OCR capabilities"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """Extract text from PDF, including OCR for image-based pages"""
        try:
            doc = fitz.open(file_path)
            full_text = ""
            
            for page_num in range(doc.page_count):
                page = doc[page_num]
                
                # Try to extract text directly
                page_text = page.get_text()
                
                # If no text found, use OCR
                if not page_text.strip():
                    # Render page as image
                    pix = page.get_pixmap()
                    img_data = pix.tobytes("ppm")
                    
                    # Convert to PIL Image and apply OCR
                    image = Image.open(io.BytesIO(img_data))
                    page_text = pytesseract.image_to_string(image)
                
                full_text += f"\n\n--- Page {page_num + 1} ---\n\n{page_text}"
            
            doc.close()
            return full_text.strip()
        
        except Exception as e:
            logger.error(f"Error processing PDF {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """Extract text from DOCX files"""
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(file_path)
            
            full_text = ""
            for paragraph in doc.paragraphs:
                full_text += paragraph.text + "\n"
            
            return full_text.strip()
        
        except Exception as e:
            logger.error(f"Error processing DOCX {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """Extract text from plain text files"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read().strip()
        except Exception as e:
            logger.error(f"Error processing TXT {file_path}: {str(e)}")
            return ""
    
    def extract_text_from_image(self, file_path: str) -> str:
        """Extract text from image files using OCR"""
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image, lang='eng')
            return text.strip()
        except Exception as e:
            logger.error(f"Error processing image {file_path}: {str(e)}")
            return ""

