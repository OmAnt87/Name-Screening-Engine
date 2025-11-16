"""
Core Name Matching Engine for KYC/AML Screening
Implements fuzzy matching using Levenshtein distance and semantic embeddings
"""

import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from typing import Dict, List, Tuple
import re


class NameMatcher:
    """
    Advanced name matching engine combining multiple similarity algorithms
    """
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize the name matcher with embedding model
        
        Args:
            model_name: HuggingFace model for semantic embeddings
        """
        self.embedding_model = SentenceTransformer(model_name)
        
    def normalize_name(self, name: str) -> str:
        """
        Normalize name for better matching
        - Convert to lowercase
        - Remove extra whitespace
        - Remove special characters
        """
        if not name or not isinstance(name, str):
            return ""
        
        # Convert to lowercase
        name = name.lower()
        
        # Remove special characters but keep spaces
        name = re.sub(r'[^a-z\s]', '', name)
        
        # Remove extra whitespace
        name = ' '.join(name.split())
        
        return name
    
    def levenshtein_similarity(self, name1: str, name2: str) -> float:
        """
        Calculate Levenshtein-based similarity ratio (0-100)
        Uses rapidfuzz for optimized performance
        """
        return fuzz.ratio(name1, name2)
    
    def partial_ratio_similarity(self, name1: str, name2: str) -> float:
        """
        Partial ratio - handles cases where one name is substring of another
        Useful for middle names, nicknames
        """
        return fuzz.partial_ratio(name1, name2)
    
    def token_sort_similarity(self, name1: str, name2: str) -> float:
        """
        Token sort ratio - handles different word orders
        e.g., "John Smith" vs "Smith John"
        """
        return fuzz.token_sort_ratio(name1, name2)
    
    def token_set_similarity(self, name1: str, name2: str) -> float:
        """
        Token set ratio - handles extra words/middle names
        e.g., "John Smith" vs "John Michael Smith"
        """
        return fuzz.token_set_ratio(name1, name2)
    
    def embedding_similarity(self, name1: str, name2: str) -> float:
        """
        Calculate semantic similarity using sentence embeddings
        Returns cosine similarity scaled to 0-100
        """
        # Generate embeddings
        embeddings = self.embedding_model.encode([name1, name2])
        
        # Calculate cosine similarity
        cosine_sim = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        
        # Scale to 0-100
        return float(cosine_sim * 100)
    
    def composite_score(self, name1: str, name2: str, 
                       weights: Dict[str, float] = None) -> Dict[str, float]:
        """
        Calculate composite similarity score using multiple algorithms
        
        Args:
            name1: First name to compare
            name2: Second name to compare
            weights: Dictionary of weights for each algorithm
            
        Returns:
            Dictionary with individual scores and weighted composite score
        """
        if weights is None:
            weights = {
                'levenshtein': 0.25,
                'partial': 0.15,
                'token_sort': 0.25,
                'token_set': 0.15,
                'embedding': 0.20
            }
        
        # Normalize names
        norm_name1 = self.normalize_name(name1)
        norm_name2 = self.normalize_name(name2)
        
        # Calculate individual scores
        scores = {
            'levenshtein': self.levenshtein_similarity(norm_name1, norm_name2),
            'partial': self.partial_ratio_similarity(norm_name1, norm_name2),
            'token_sort': self.token_sort_similarity(norm_name1, norm_name2),
            'token_set': self.token_set_similarity(norm_name1, norm_name2),
            'embedding': self.embedding_similarity(norm_name1, norm_name2)
        }
        
        # Calculate weighted composite score
        composite = sum(scores[key] * weights[key] for key in weights.keys())
        scores['composite'] = composite
        
        return scores
    
    def classify_match(self, score: float, 
                      high_threshold: float = 85.0,
                      low_threshold: float = 70.0) -> str:
        """
        Classify match based on similarity score
        
        Args:
            score: Composite similarity score (0-100)
            high_threshold: Threshold for definite match
            low_threshold: Threshold for possible match
            
        Returns:
            Classification: 'MATCH', 'POSSIBLE MATCH', or 'NO MATCH'
        """
        if score >= high_threshold:
            return 'MATCH'
        elif score >= low_threshold:
            return 'POSSIBLE MATCH'
        else:
            return 'NO MATCH'
    
    def get_name_differences(self, name1: str, name2: str) -> List[Tuple[str, str, str]]:
        """
        Identify specific differences between two names
        Returns list of (operation, text1, text2) tuples
        """
        import difflib
        
        norm_name1 = self.normalize_name(name1)
        norm_name2 = self.normalize_name(name2)
        
        # Use difflib to get detailed differences
        matcher = difflib.SequenceMatcher(None, norm_name1, norm_name2)
        differences = []
        
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'replace':
                differences.append(('replace', norm_name1[i1:i2], norm_name2[j1:j2]))
            elif tag == 'delete':
                differences.append(('delete', norm_name1[i1:i2], ''))
            elif tag == 'insert':
                differences.append(('insert', '', norm_name2[j1:j2]))
        
        return differences
    
    def screen_name(self, customer_name: str, watchlist_names: List[str],
                   high_threshold: float = 85.0,
                   low_threshold: float = 70.0) -> List[Dict]:
        """
        Screen a customer name against a watchlist
        
        Args:
            customer_name: Name to screen
            watchlist_names: List of watchlist names to check against
            high_threshold: Threshold for definite match
            low_threshold: Threshold for possible match
            
        Returns:
            List of matches sorted by score (highest first)
        """
        results = []
        
        for watchlist_name in watchlist_names:
            scores = self.composite_score(customer_name, watchlist_name)
            classification = self.classify_match(
                scores['composite'], high_threshold, low_threshold
            )
            
            # Only include matches and possible matches
            if classification != 'NO MATCH':
                differences = self.get_name_differences(customer_name, watchlist_name)
                
                results.append({
                    'customer_name': customer_name,
                    'watchlist_name': watchlist_name,
                    'composite_score': scores['composite'],
                    'levenshtein_score': scores['levenshtein'],
                    'partial_score': scores['partial'],
                    'token_sort_score': scores['token_sort'],
                    'token_set_score': scores['token_set'],
                    'embedding_score': scores['embedding'],
                    'classification': classification,
                    'differences': differences
                })
        
        # Sort by composite score (highest first)
        results.sort(key=lambda x: x['composite_score'], reverse=True)
        
        return results
