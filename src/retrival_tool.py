
from typing import Dict, List, Optional, Tuple, Any
import logging
from vector_db_tools import ContractLifecycleManager
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CLMRetrieval:
    """Retrieval interface for querying the contract database"""
    
    def __init__(self, clm_manager: ContractLifecycleManager):
        self.clm_manager = clm_manager
    
    def search_contracts(self, query: str, 
                        n_results: int = 5, 
                        file_filter: Optional[str] = None,
                        date_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Search contracts with optional filters"""
        
        where_filter = {}
        
        if file_filter:
            where_filter['file_name'] = file_filter
        
        if date_filter:
            where_filter['modified_time'] = {"$gte": date_filter}
        
        results = self.clm_manager.query_documents(
            query=query,
            n_results=n_results,
            where_filter=where_filter if where_filter else None
        )
        
        # Format results
        formatted_results = []
        for i in range(len(results['documents'])):
            formatted_results.append({
                'content': results['documents'][i],
                'metadata': results['metadatas'][i],
                'similarity_score': 1 - results['distances'][i],  # Convert distance to similarity
                'id': results['ids'][i]
            })
        
        return formatted_results
    
    def get_document_by_filename(self, filename: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document"""
        return self.search_contracts("", file_filter=filename, n_results=100)