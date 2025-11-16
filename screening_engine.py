"""
Name Screening Engine
Orchestrates the screening process for customer lists against watchlists
"""

import pandas as pd
from typing import List, Dict, Optional
from name_matcher import NameMatcher
import json


class ScreeningEngine:
    """
    Main screening engine for batch processing customer lists
    """
    
    def __init__(self):
        """Initialize the screening engine with name matcher"""
        self.matcher = NameMatcher()
        self.customer_data = None
        self.watchlist_data = None
        self.screening_results = None
        
    def load_customer_list(self, file_path: str = None, 
                          dataframe: pd.DataFrame = None) -> pd.DataFrame:
        """
        Load customer list from file or dataframe
        Expected columns: 'name', 'country' (optional: 'customer_id')
        """
        if dataframe is not None:
            self.customer_data = dataframe
        elif file_path:
            if file_path.endswith('.csv'):
                self.customer_data = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                self.customer_data = pd.read_excel(file_path)
            else:
                raise ValueError("Unsupported file format. Use CSV or Excel.")
        else:
            raise ValueError("Must provide either file_path or dataframe")
        
        # Validate required columns
        if 'name' not in self.customer_data.columns:
            raise ValueError("Customer list must have 'name' column")
        
        # Add customer_id if not present
        if 'customer_id' not in self.customer_data.columns:
            self.customer_data['customer_id'] = range(1, len(self.customer_data) + 1)
        
        return self.customer_data
    
    def load_watchlist(self, file_path: str = None,
                      dataframe: pd.DataFrame = None) -> pd.DataFrame:
        """
        Load watchlist from file or dataframe
        Expected columns: 'name', 'risk_category' (optional: 'country', 'description')
        """
        if dataframe is not None:
            self.watchlist_data = dataframe
        elif file_path:
            if file_path.endswith('.csv'):
                self.watchlist_data = pd.read_csv(file_path)
            elif file_path.endswith(('.xlsx', '.xls')):
                self.watchlist_data = pd.read_excel(file_path)
            else:
                raise ValueError("Unsupported file format. Use CSV or Excel.")
        else:
            raise ValueError("Must provide either file_path or dataframe")
        
        # Validate required columns
        if 'name' not in self.watchlist_data.columns:
            raise ValueError("Watchlist must have 'name' column")
        
        # Add risk_category if not present
        if 'risk_category' not in self.watchlist_data.columns:
            self.watchlist_data['risk_category'] = 'Unknown'
        
        return self.watchlist_data
    
    def screen_customers(self, 
                        high_threshold: float = 85.0,
                        low_threshold: float = 70.0,
                        country_filter: Optional[str] = None) -> pd.DataFrame:
        """
        Screen all customers against the watchlist
        
        Args:
            high_threshold: Score threshold for definite match (0-100)
            low_threshold: Score threshold for possible match (0-100)
            country_filter: Optional country filter for targeted screening
            
        Returns:
            DataFrame with screening results
        """
        if self.customer_data is None:
            raise ValueError("Customer list not loaded. Call load_customer_list() first.")
        
        if self.watchlist_data is None:
            raise ValueError("Watchlist not loaded. Call load_watchlist() first.")
        
        all_results = []
        
        # Get watchlist names
        watchlist_names = self.watchlist_data['name'].tolist()
        
        # Screen each customer
        for idx, customer_row in self.customer_data.iterrows():
            customer_name = customer_row['name']
            customer_id = customer_row.get('customer_id', idx)
            customer_country = customer_row.get('country', 'Unknown')
            
            # Apply country filter if specified
            if country_filter and customer_country != country_filter:
                continue
            
            # Screen against watchlist
            matches = self.matcher.screen_name(
                customer_name, 
                watchlist_names,
                high_threshold,
                low_threshold
            )
            
            # Add customer and watchlist metadata to results
            for match in matches:
                # Find watchlist entry details
                watchlist_entry = self.watchlist_data[
                    self.watchlist_data['name'] == match['watchlist_name']
                ].iloc[0]
                
                result = {
                    'customer_id': customer_id,
                    'customer_name': customer_name,
                    'customer_country': customer_country,
                    'watchlist_name': match['watchlist_name'],
                    'watchlist_risk_category': watchlist_entry.get('risk_category', 'Unknown'),
                    'watchlist_country': watchlist_entry.get('country', 'Unknown'),
                    'watchlist_description': watchlist_entry.get('description', ''),
                    'composite_score': round(match['composite_score'], 2),
                    'levenshtein_score': round(match['levenshtein_score'], 2),
                    'partial_score': round(match['partial_score'], 2),
                    'token_sort_score': round(match['token_sort_score'], 2),
                    'token_set_score': round(match['token_set_score'], 2),
                    'embedding_score': round(match['embedding_score'], 2),
                    'classification': match['classification'],
                    'differences': json.dumps(match['differences'])
                }
                
                all_results.append(result)
        
        # Convert to DataFrame
        if all_results:
            self.screening_results = pd.DataFrame(all_results)
        else:
            # Return empty DataFrame with expected columns
            self.screening_results = pd.DataFrame(columns=[
                'customer_id', 'customer_name', 'customer_country',
                'watchlist_name', 'watchlist_risk_category', 'watchlist_country',
                'composite_score', 'classification'
            ])
        
        return self.screening_results
    
    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics of screening results
        """
        if self.screening_results is None or len(self.screening_results) == 0:
            return {
                'total_customers_screened': len(self.customer_data) if self.customer_data is not None else 0,
                'total_matches': 0,
                'definite_matches': 0,
                'possible_matches': 0,
                'customers_with_matches': 0,
                'high_risk_matches': 0
            }
        
        stats = {
            'total_customers_screened': len(self.customer_data),
            'total_matches': len(self.screening_results),
            'definite_matches': len(self.screening_results[
                self.screening_results['classification'] == 'MATCH'
            ]),
            'possible_matches': len(self.screening_results[
                self.screening_results['classification'] == 'POSSIBLE MATCH'
            ]),
            'customers_with_matches': self.screening_results['customer_id'].nunique(),
            'high_risk_matches': len(self.screening_results[
                self.screening_results['watchlist_risk_category'].isin(['High', 'Critical'])
            ]) if 'watchlist_risk_category' in self.screening_results.columns else 0
        }
        
        return stats
    
    def export_results(self, file_path: str, format: str = 'csv'):
        """
        Export screening results to file
        
        Args:
            file_path: Path to save results
            format: 'csv' or 'excel'
        """
        if self.screening_results is None:
            raise ValueError("No screening results to export. Run screen_customers() first.")
        
        if format == 'csv':
            self.screening_results.to_csv(file_path, index=False)
        elif format == 'excel':
            self.screening_results.to_excel(file_path, index=False)
        else:
            raise ValueError("Format must be 'csv' or 'excel'")
    
    def get_customer_matches(self, customer_id) -> pd.DataFrame:
        """
        Get all matches for a specific customer
        """
        if self.screening_results is None:
            return pd.DataFrame()
        
        return self.screening_results[
            self.screening_results['customer_id'] == customer_id
        ]

