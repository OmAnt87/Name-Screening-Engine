# Name Screening Engine for KYC/AML

A professional fuzzy matching tool for sanctions and watchlist screening, designed for Know Your Customer (KYC) and Anti-Money Laundering (AML) compliance.

## Overview

This application provides sophisticated name matching capabilities to screen customer lists against sanctions watchlists. It uses multiple fuzzy matching algorithms including Levenshtein distance, token-based matching, and AI-powered semantic embeddings to handle:

- Misspellings
- Different name orders
- Extra middle names
- Variations in transliteration
- Partial name matches

## Features

### Core Functionality
- **Multi-Algorithm Matching**: Combines Levenshtein distance, partial ratio, token sort, and token set matching
- **AI Semantic Embeddings**: Uses sentence transformers for semantic similarity (optional)
- **Country Matching**: Boosts scores when customer and watchlist countries match
- **Risk Classification**: Automatically classifies results as MATCH, POSSIBLE MATCH, or NO MATCH
- **Adjustable Thresholds**: Real-time threshold adjustment via slider controls

### User Interface
- **File Upload**: Support for CSV and Excel files
- **Sample Data**: Built-in sample datasets for testing
- **Visual Highlighting**: Character-level difference highlighting between names
- **Filtering**: Filter results by classification type
- **Export**: Download screening results as CSV
- **Real-time Metrics**: Dashboard showing match statistics

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. The first run will download the AI model (approximately 80MB). This happens automatically when embeddings are enabled.

## Usage

### Starting the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using Sample Data

1. Click "Load Sample Customer Data" to load 20 sample customers
2. Click "Load Sample Watchlist Data" to load 20 sample watchlist entries
3. Adjust thresholds in the sidebar if desired
4. Click "Screen Customers Against Watchlist" to run the screening

### Using Your Own Data

#### File Format

Both customer and watchlist files should be CSV or Excel format with the following columns:

**Required:**
- `name`: Full name of the person/entity

**Optional:**
- `country`: Country of origin/residence

#### Example CSV Format:

```csv
name,country
John Michael Smith,USA
Mohammed Ali Hassan,UAE
Vladimir Putin,Russia
```

#### Steps:

1. Prepare your customer list and watchlist files
2. Upload files using the file upload buttons
3. Review the loaded data in the preview tables
4. Configure matching parameters in the sidebar:
   - Enable/disable AI embeddings
   - Set "Definite Match" threshold (default: 85%)
   - Set "Possible Match" threshold (default: 70%)
5. Click "Screen Customers Against Watchlist"
6. Review results and export if needed

## Configuration

### Similarity Thresholds

**Definite Match Threshold (default: 85%)**
- Scores at or above this threshold are classified as MATCH
- Indicates high confidence that names refer to the same entity
- Recommended range: 80-90%

**Possible Match Threshold (default: 70%)**
- Scores between this and the definite match threshold are classified as POSSIBLE MATCH
- Indicates names are similar enough to warrant manual review
- Recommended range: 65-80%

**Below Possible Match Threshold**
- Classified as NO MATCH
- Low similarity, unlikely to be the same entity

### AI Embeddings

**Enabled (default):**
- Uses semantic understanding of names
- Better at handling different name structures
- Slightly slower processing
- Requires ~80MB model download on first use

**Disabled:**
- Uses only Levenshtein-based fuzzy matching
- Faster processing
- Still highly effective for most use cases

## Understanding Results

### Classification Types

**MATCH (Red)**
- High similarity score (≥85% by default)
- Strong indication of the same entity
- Requires immediate attention and investigation

**POSSIBLE MATCH (Yellow)**
- Moderate similarity score (70-85% by default)
- Names are similar but not identical
- Requires manual review to determine if it's the same entity

**NO MATCH (Green)**
- Low similarity score (<70% by default)
- Names are sufficiently different
- Likely not the same entity

### Name Comparison Visualization

The application highlights differences between customer and watchlist names:

- **Green text**: Characters that match exactly
- **Red background**: Characters that differ or are replaced
- **Strikethrough**: Characters deleted from customer name

### Similarity Score

The similarity score (0-100%) represents how closely two names match:

- **90-100%**: Nearly identical (minor spelling variations)
- **80-89%**: Very similar (different order, extra names)
- **70-79%**: Moderately similar (some common elements)
- **Below 70%**: Low similarity

## Technical Details

### Matching Algorithms

1. **Ratio**: Basic Levenshtein distance
2. **Partial Ratio**: Best matching substring
3. **Token Sort Ratio**: Compares sorted tokens (handles name order)
4. **Token Set Ratio**: Compares token sets (handles extra names)
5. **Semantic Embeddings**: AI-based semantic similarity (optional)

### Weighted Scoring

The final similarity score is calculated as:

**With embeddings:**
- 70% fuzzy matching (weighted combination of above algorithms)
- 30% semantic embedding similarity

**Without embeddings:**
- 100% fuzzy matching

**Country boost:**
- 10% score increase when countries match (capped at 100%)

## File Structure

```
AML Project 2/
├── app.py                    # Main Streamlit application
├── matching_engine.py        # Core matching algorithms
├── requirements.txt          # Python dependencies
├── sample_customers.csv      # Sample customer data
├── sample_watchlist.csv      # Sample watchlist data
└── README.md                 # This file
```

## Use Cases

### Financial Institutions
- Screen new customers during onboarding
- Periodic rescreening of existing customers
- Transaction monitoring

### Compliance Teams
- Sanctions compliance
- PEP (Politically Exposed Persons) screening
- Adverse media screening

### Law Enforcement
- Watchlist matching
- Person of interest identification
- Cross-reference investigations

## Limitations

- Name matching is probabilistic, not deterministic
- Cultural name variations may affect accuracy
- Always requires human review for final decisions
- Not a replacement for official OFAC/SDN screening
- Sample watchlist is synthetic and for demonstration only

## Best Practices

1. **Always review matches manually**: Automated screening is a tool, not a decision
2. **Adjust thresholds based on risk appetite**: Higher risk tolerance = lower thresholds
3. **Consider context**: Country, date of birth, and other attributes improve accuracy
4. **Regular updates**: Keep watchlists current with official sources
5. **Document decisions**: Maintain audit trail of screening decisions
6. **Test thoroughly**: Validate with known matches before production use

## Performance

- **Small datasets** (<1000 records): Near-instant results
- **Medium datasets** (1000-10000 records): 1-10 seconds
- **Large datasets** (>10000 records): May take several minutes

Performance depends on:
- Number of customers and watchlist entries
- Whether AI embeddings are enabled
- System hardware (CPU/RAM)

## Troubleshooting

### Model Download Issues
If the AI model fails to download:
- Check internet connection
- Disable AI embeddings in sidebar
- Manually download model: `python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"`

### File Upload Errors
- Ensure CSV files use UTF-8 encoding
- Verify column names are exactly 'name' and 'country'
- Check for empty rows or malformed data

### Slow Performance
- Disable AI embeddings for faster processing
- Reduce dataset size
- Close other applications to free up memory

## Future Enhancements

Potential improvements for production deployment:
- Database integration for large-scale screening
- Batch processing with progress tracking
- API endpoint for programmatic access
- Additional data fields (DOB, address, ID numbers)
- Machine learning model for threshold optimization
- Integration with official OFAC/UN/EU sanctions lists
- Audit logging and compliance reporting
- Multi-language support

## License

This is a demonstration project for educational purposes. Not intended for production use without proper validation and compliance review.

## Support

For questions or issues, please review the code comments and this documentation. This is a portfolio/demonstration project showcasing AML/KYC screening capabilities.
