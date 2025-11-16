import pandas as pd
import numpy as np
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer
from typing import Tuple, List, Dict
import re


class NameScreeningEngine:
    """
    Core engine for fuzzy name matching against sanctions/watchlists.
    Combines Levenshtein distance and semantic embeddings for robust matching.
    """
    
    def __init__(self, use_embeddings: bool = True):
        """
        Initialize the screening engine.
        
        Args:
            use_embeddings: Whether to use semantic embeddings (slower but more accurate)
        """
        self.use_embeddings = use_embeddings
        self.model = None
        
        if use_embeddings:
            try:
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
            except Exception as e:
                print(f"Warning: Could not load embedding model: {e}")
                self.use_embeddings = False
    
    def normalize_name(self, name: str) -> str:
        """
        Normalize name for better matching.
        Removes extra spaces, converts to lowercase, removes special characters.
        """
        if pd.isna(name):
            return ""
        
        name = str(name).lower()
        name = re.sub(r'[^\w\s]', ' ', name)
        name = ' '.join(name.split())
        return name
    
    def calculate_levenshtein_score(self, name1: str, name2: str) -> float:
        """
        Calculate similarity using multiple Levenshtein-based metrics.
        Returns a score between 0 and 100.
        """
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        if not name1_norm or not name2_norm:
            return 0.0
        
        ratio_score = fuzz.ratio(name1_norm, name2_norm)
        partial_score = fuzz.partial_ratio(name1_norm, name2_norm)
        token_sort_score = fuzz.token_sort_ratio(name1_norm, name2_norm)
        token_set_score = fuzz.token_set_ratio(name1_norm, name2_norm)
        
        weighted_score = (
            ratio_score * 0.2 +
            partial_score * 0.2 +
            token_sort_score * 0.3 +
            token_set_score * 0.3
        )
        
        return weighted_score
    
    def calculate_embedding_similarity(self, name1: str, name2: str) -> float:
        """
        Calculate semantic similarity using sentence embeddings.
        Returns a score between 0 and 100.
        """
        if not self.use_embeddings or self.model is None:
            return 0.0
        
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        if not name1_norm or not name2_norm:
            return 0.0
        
        try:
            embeddings = self.model.encode([name1_norm, name2_norm])
            cosine_sim = np.dot(embeddings[0], embeddings[1]) / (
                np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
            )
            return float(cosine_sim * 100)
        except Exception as e:
            print(f"Embedding calculation error: {e}")
            return 0.0
    
    def calculate_combined_score(self, name1: str, name2: str) -> Dict[str, float]:
        """
        Calculate combined similarity score using both methods.
        
        Returns:
            Dictionary with levenshtein_score, embedding_score, and final_score
        """
        levenshtein_score = self.calculate_levenshtein_score(name1, name2)
        
        if self.use_embeddings:
            embedding_score = self.calculate_embedding_similarity(name1, name2)
            final_score = (levenshtein_score * 0.6) + (embedding_score * 0.4)
        else:
            embedding_score = 0.0
            final_score = levenshtein_score
        
        return {
            'levenshtein_score': round(levenshtein_score, 2),
            'embedding_score': round(embedding_score, 2),
            'final_score': round(final_score, 2)
        }
    
    def classify_match(self, score: float, high_threshold: float = 85.0, 
                      low_threshold: float = 70.0) -> str:
        """
        Classify the match based on similarity score.
        
        Args:
            score: Similarity score (0-100)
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
    
    def find_best_matches(self, customer_name: str, watchlist_names: List[str],
                         top_n: int = 5) -> List[Tuple[str, Dict[str, float]]]:
        """
        Find the top N best matches from the watchlist.
        
        Args:
            customer_name: Name to screen
            watchlist_names: List of watchlist names
            top_n: Number of top matches to return
            
        Returns:
            List of tuples (watchlist_name, scores_dict)
        """
        matches = []
        
        for watchlist_name in watchlist_names:
            scores = self.calculate_combined_score(customer_name, watchlist_name)
            matches.append((watchlist_name, scores))
        
        matches.sort(key=lambda x: x[1]['final_score'], reverse=True)
        return matches[:top_n]
    
    def screen_customers(self, customers_df: pd.DataFrame, watchlist_df: pd.DataFrame,
                        high_threshold: float = 85.0, low_threshold: float = 70.0,
                        name_column: str = 'name', country_column: str = 'country') -> pd.DataFrame:
        """
        Screen all customers against the watchlist.
        
        Args:
            customers_df: DataFrame with customer information
            watchlist_df: DataFrame with watchlist names
            high_threshold: Threshold for definite match
            low_threshold: Threshold for possible match
            name_column: Name of the column containing names
            country_column: Name of the column containing countries
            
        Returns:
            DataFrame with screening results
        """
        results = []
        watchlist_names = watchlist_df[name_column].tolist()
        
        for idx, customer_row in customers_df.iterrows():
            customer_name = customer_row[name_column]
            customer_country = customer_row.get(country_column, 'Unknown')
            
            best_matches = self.find_best_matches(customer_name, watchlist_names, top_n=1)
            
            if best_matches:
                best_match_name, scores = best_matches[0]
                final_score = scores['final_score']
                classification = self.classify_match(final_score, high_threshold, low_threshold)
                
                watchlist_country = watchlist_df[watchlist_df[name_column] == best_match_name][country_column].values
                watchlist_country = watchlist_country[0] if len(watchlist_country) > 0 else 'Unknown'
                
                results.append({
                    'customer_name': customer_name,
                    'customer_country': customer_country,
                    'matched_watchlist_name': best_match_name,
                    'watchlist_country': watchlist_country,
                    'levenshtein_score': scores['levenshtein_score'],
                    'embedding_score': scores['embedding_score'],
                    'final_score': final_score,
                    'classification': classification
                })
            else:
                results.append({
                    'customer_name': customer_name,
                    'customer_country': customer_country,
                    'matched_watchlist_name': 'N/A',
                    'watchlist_country': 'N/A',
                    'levenshtein_score': 0.0,
                    'embedding_score': 0.0,
                    'final_score': 0.0,
                    'classification': 'NO MATCH'
                })
        
        return pd.DataFrame(results)
    
    def highlight_differences(self, name1: str, name2: str) -> Tuple[str, str]:
        """
        Identify character-level differences between two names.
        
        Returns:
            Tuple of (name1_highlighted, name2_highlighted) with difference markers
        """
        name1_norm = self.normalize_name(name1)
        name2_norm = self.normalize_name(name2)
        
        words1 = name1_norm.split()
        words2 = name2_norm.split()
        
        highlighted1 = []
        highlighted2 = []
        
        for word in words1:
            if word not in words2:
                highlighted1.append(f"**{word}**")
            else:
                highlighted1.append(word)
        
        for word in words2:
            if word not in words1:
                highlighted2.append(f"**{word}**")
            else:
                highlighted2.append(word)
        
        return ' '.join(highlighted1), ' '.join(highlighted2)

