import pandas as pd
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import difflib


class NameScreeningEngine:
    """
    Core engine for fuzzy name matching against watchlists.
    Implements multiple matching algorithms for robust KYC/AML screening.
    """
    
    def __init__(self, use_embeddings: bool = True):
        self.use_embeddings = use_embeddings
        if use_embeddings:
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def normalize_name(self, name: str) -> str:
        """Normalize name for comparison."""
        if pd.isna(name):
            return ""
        return ' '.join(name.upper().split())
    
    def levenshtein_similarity(self, name1: str, name2: str) -> float:
        """Calculate Levenshtein-based similarity score (0-100)."""
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        # Use multiple fuzzy matching strategies
        ratio = fuzz.ratio(name1_norm, name2_norm)
        partial_ratio = fuzz.partial_ratio(name1_norm, name2_norm)
        token_sort_ratio = fuzz.token_sort_ratio(name1_norm, name2_norm)
        token_set_ratio = fuzz.token_set_ratio(name1_norm, name2_norm)
        
        # Weighted average favoring token-based matching
        score = (ratio * 0.2 + partial_ratio * 0.2 + 
                token_sort_ratio * 0.3 + token_set_ratio * 0.3)
        
        return score
    
    def embedding_similarity(self, name1: str, name2: str) -> float:
        """Calculate cosine similarity using sentence embeddings (0-100)."""
        if not self.use_embeddings:
            return 0.0
        
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        embeddings = self.model.encode([name1_norm, name2_norm])
        
        # Cosine similarity
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        
        # Convert to 0-100 scale
        return float(similarity * 100)
    
    def combined_similarity(self, name1: str, name2: str) -> float:
        """Combine Levenshtein and embedding similarity."""
        lev_score = self.levenshtein_similarity(name1, name2)
        
        if self.use_embeddings:
            emb_score = self.embedding_similarity(name1, name2)
            # Weight Levenshtein more heavily (70/30)
            return lev_score * 0.7 + emb_score * 0.3
        
        return lev_score
    
    def get_name_diff(self, name1: str, name2: str) -> List[Tuple[str, str]]:
        """
        Get character-level differences between two names.
        Returns list of (tag, text) tuples for highlighting.
        """
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        matcher = difflib.SequenceMatcher(None, name1_norm, name2_norm)
        diff_result = []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'equal':
                diff_result.append(('equal', name1_norm[i1:i2]))
            elif tag == 'replace':
                diff_result.append(('replace', name1_norm[i1:i2]))
            elif tag == 'delete':
                diff_result.append(('delete', name1_norm[i1:i2]))
            elif tag == 'insert':
                diff_result.append(('insert', ''))
        
        return diff_result
    
    def classify_match(self, score: float, threshold_match: float, 
                      threshold_possible: float) -> str:
        """
        Classify match based on similarity score.
        
        Args:
            score: Similarity score (0-100)
            threshold_match: Threshold for definite match
            threshold_possible: Threshold for possible match
        
        Returns:
            'MATCH', 'POSSIBLE MATCH', or 'NO MATCH'
        """
        if score >= threshold_match:
            return 'MATCH'
        elif score >= threshold_possible:
            return 'POSSIBLE MATCH'
        else:
            return 'NO MATCH'
    
    def screen_customers(self, customers_df: pd.DataFrame, 
                        watchlist_df: pd.DataFrame,
                        threshold_match: float = 85.0,
                        threshold_possible: float = 70.0) -> pd.DataFrame:
        """
        Screen customer list against watchlist.
        
        Args:
            customers_df: DataFrame with 'name' and 'country' columns
            watchlist_df: DataFrame with 'name' and 'country' columns
            threshold_match: Score threshold for definite match
            threshold_possible: Score threshold for possible match
        
        Returns:
            DataFrame with screening results
        """
        results = []
        
        for idx, customer in customers_df.iterrows():
            customer_name = customer['name']
            customer_country = customer.get('country', 'N/A')
            
            best_match = None
            best_score = 0.0
            
            # Compare against all watchlist entries
            for _, watchlist_entry in watchlist_df.iterrows():
                watchlist_name = watchlist_entry['name']
                watchlist_country = watchlist_entry.get('country', 'N/A')
                
                # Calculate similarity
                score = self.combined_similarity(customer_name, watchlist_name)
                
                # Boost score if countries match
                if (customer_country != 'N/A' and watchlist_country != 'N/A' and 
                    customer_country.upper() == watchlist_country.upper()):
                    score = min(100.0, score * 1.1)
                
                # Track best match
                if score > best_score:
                    best_score = score
                    best_match = {
                        'customer_name': customer_name,
                        'customer_country': customer_country,
                        'watchlist_name': watchlist_name,
                        'watchlist_country': watchlist_country,
                        'similarity_score': round(score, 2),
                        'classification': self.classify_match(
                            score, threshold_match, threshold_possible
                        )
                    }
            
            if best_match:
                results.append(best_match)
        
        return pd.DataFrame(results)

