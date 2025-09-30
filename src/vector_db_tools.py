import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import logging
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
# Document processing imports
from langchain_core.documents import Document
from extraction_tools import DocumentProcessor
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ContractLifecycleManager:
    """Main class for managing contract documents with ChromaDB vector storage"""
    
    SUPPORTED_EXTENSIONS = {'.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.tiff', '.bmp'}
    
    def __init__(self, 
                 documents_path: str,
                 vector_db_path: str,
                 collection_name: str = "ContractCollection",
                 ollama_url: str = "http://localhost:11434",
                 embedding_model: str = "snowflake-arctic-embed2:latest"):
        
        self.documents_path = Path(documents_path)
        self.vector_db_path = Path(vector_db_path)
        self.collection_name = collection_name
        self.metadata_file = self.vector_db_path / "file_metadata.json"
        
        # Initialize components
        self.document_processor = DocumentProcessor()
        self.chroma_client = chromadb.PersistentClient(path=str(self.vector_db_path))
        self.ollama_ef = OllamaEmbeddingFunction(
            url=ollama_url,
            model_name=embedding_model
        )
        
        # Create directories
        self.vector_db_path.mkdir(exist_ok=True, parents=True)
        
        # Initialize collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.ollama_ef
        )
        
        # Load existing metadata
        self.file_metadata = self._load_metadata()
        
        logger.info(f"CLM System initialized with documents path: {self.documents_path}")
    
    def _load_metadata(self) -> Dict[str, Dict[str, Any]]:
        """Load file metadata from storage"""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Could not load metadata file: {e}")
        return {}
    
    def _save_metadata(self):
        """Save file metadata to storage"""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.file_metadata, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Could not save metadata file: {e}")
    
    def _get_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of file for change detection"""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.error(f"Could not calculate hash for {file_path}: {e}")
            return ""
    
    def _extract_text_locally(self, file_path: Path) -> str:
        """Extract text using local processing methods"""
        extension = file_path.suffix.lower()
        
        if extension == '.pdf':
            return self.document_processor.extract_text_from_pdf(str(file_path))
        elif extension == '.docx':
            return self.document_processor.extract_text_from_docx(str(file_path))
        elif extension == '.txt':
            return self.document_processor.extract_text_from_txt(str(file_path))
        elif extension in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
            return self.document_processor.extract_text_from_image(str(file_path))
        else:
            logger.warning(f"Unsupported file type: {extension}")
            return ""
    
    def _process_single_document(self, file_path: Path) -> List[Document]:
        """Process a single document and return chunked documents"""
        logger.info(f"Processing document: {file_path.name}")
        
        # Extract text using local processing
        text = self._extract_text_locally(file_path)
        
        if not text:
            logger.warning(f"No text extracted from {file_path}")
            return []
        
        # Create base metadata
        file_stats = file_path.stat()
        base_metadata = {
            'file_name': file_path.stem,
            'file_extension': file_path.suffix,
            'file_size': file_stats.st_size,
            'modified_time': datetime.fromtimestamp(file_stats.st_mtime).isoformat(),
            'processed_time': datetime.now().isoformat(),
            'processing_method': 'local'
        }
        
        # Standard text chunking
        chunks = self.document_processor.text_splitter.split_text(text)
        documents = []
        
        for i, chunk in enumerate(chunks):
            chunk_metadata = base_metadata.copy()
            chunk_metadata.update({
                'chunk_index': i,
                'chunk_id': f"{file_path.stem}_chunk_{i}"
            })
            
            documents.append(Document(
                page_content=chunk,
                metadata=chunk_metadata
            ))
        
        return documents
    
    def _get_document_id(self, doc: Document) -> str:
        """Generate unique ID for document chunk"""
        content_hash = hashlib.md5(doc.page_content.encode()).hexdigest()[:8]
        return f"{doc.metadata['file_name']}_{doc.metadata['chunk_index']}_{content_hash}"
    
    def _scan_for_changes(self) -> Tuple[List[Path], List[Path], List[str]]:
        """Scan for new, modified, and deleted files"""
        current_files = {}
        new_files = []
        modified_files = []
        deleted_files = []
        
        # Scan current directory
        if self.documents_path.exists():
            for file_path in self.documents_path.rglob('*'):
                if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_EXTENSIONS:
                    file_hash = self._get_file_hash(file_path)
                    relative_path = str(file_path.relative_to(self.documents_path))
                    current_files[relative_path] = {
                        'hash': file_hash,
                        'path': file_path,
                        'modified_time': file_path.stat().st_mtime
                    }
        
        # Check for new and modified files
        for rel_path, file_info in current_files.items():
            if rel_path not in self.file_metadata:
                new_files.append(file_info['path'])
            elif self.file_metadata[rel_path]['hash'] != file_info['hash']:
                modified_files.append(file_info['path'])
        
        # Check for deleted files
        for rel_path in self.file_metadata:
            if rel_path not in current_files:
                deleted_files.append(rel_path)
        
        return new_files, modified_files, deleted_files
    
    def _add_documents_to_db(self, documents: List[Document]):
        """Add document chunks to ChromaDB"""
        if not documents:
            return
        
        ids = [self._get_document_id(doc) for doc in documents]
        contents = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        try:
            self.collection.upsert(
                ids=ids,
                documents=contents,
                metadatas=metadatas
            )
            logger.info(f"Added {len(documents)} chunks to database")
        except Exception as e:
            logger.error(f"Error adding documents to database: {e}")
    
    def _remove_documents_from_db(self, file_name: str):
        """Remove all chunks for a specific file from ChromaDB"""
        try:
            self.collection.delete(where={"file_name": file_name})
            logger.info(f"Removed documents for file: {file_name}")
        except Exception as e:
            logger.error(f"Error removing documents for {file_name}: {e}")
    
    def process_documents(self, force_reprocess: bool = False) -> Dict[str, int]:
        """Process all documents and update the vector database"""
        logger.info("Starting document processing pipeline...")
        
        stats = {
            'new_files': 0,
            'modified_files': 0,
            'deleted_files': 0,
            'total_chunks': 0
        }
        
        if force_reprocess:
            # Clear all data and reprocess everything
            logger.info("Force reprocessing - clearing database...")
            try:
                self.chroma_client.delete_collection(self.collection_name)
                self.collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    embedding_function=self.ollama_ef
                )
                self.file_metadata = {}
            except Exception as e:
                logger.warning(f"Could not clear collection: {e}")
        
        # Scan for changes
        new_files, modified_files, deleted_files = self._scan_for_changes()
        
        # Process deleted files
        for deleted_file in deleted_files:
            file_name = Path(deleted_file).stem
            self._remove_documents_from_db(file_name)
            del self.file_metadata[deleted_file]
            stats['deleted_files'] += 1
        
        # Process new and modified files
        all_files_to_process = [(f, 'new') for f in new_files] + [(f, 'modified') for f in modified_files]
        
        for file_path, change_type in all_files_to_process:
            try:
                # Remove existing chunks if modified
                if change_type == 'modified':
                    self._remove_documents_from_db(file_path.stem)
                
                # Process document
                documents = self._process_single_document(file_path)
                
                if documents:
                    # Add to database
                    self._add_documents_to_db(documents)
                    
                    # Update metadata
                    rel_path = str(file_path.relative_to(self.documents_path))
                    self.file_metadata[rel_path] = {
                        'hash': self._get_file_hash(file_path),
                        'processed_time': datetime.now().isoformat(),
                        'chunk_count': len(documents)
                    }
                    
                    stats['total_chunks'] += len(documents)
                    
                    if change_type == 'new':
                        stats['new_files'] += 1
                    else:
                        stats['modified_files'] += 1
                
            except Exception as e:
                logger.error(f"Error processing {file_path}: {e}")
        
        # Save metadata
        self._save_metadata()
        
        logger.info(f"Processing complete. Stats: {stats}")
        return stats
    
    def query_documents(self, query: str, n_results: int = 5, where_filter: Optional[Dict] = None) -> Dict[str, Any]:
        """Query the document database"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter
            )
            
            return {
                'documents': results['documents'][0] if results['documents'] else [],
                'metadatas': results['metadatas'][0] if results['metadatas'] else [],
                'distances': results['distances'][0] if results['distances'] else [],
                'ids': results['ids'][0] if results['ids'] else []
            }
        
        except Exception as e:
            logger.error(f"Error querying database: {e}")
            return {'documents': [], 'metadatas': [], 'distances': [], 'ids': []}
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            return {
                'total_chunks': count,
                'total_files': len(self.file_metadata),
                'collection_name': self.collection_name,
                'last_updated': max([meta.get('processed_time', '') for meta in self.file_metadata.values()]) if self.file_metadata else None
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {'total_chunks': 0, 'total_files': 0, 'collection_name': self.collection_name}
