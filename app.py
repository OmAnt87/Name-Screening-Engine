import streamlit as st
import pandas as pd
import io
from matching_engine import NameScreeningEngine


st.set_page_config(
    page_title="Name Screening Engine",
    page_icon="🔍",
    layout="wide"
)


def highlight_differences(customer_name: str, watchlist_name: str, engine: NameScreeningEngine) -> str:
    """Generate HTML with highlighted differences between names."""
    diff = engine.get_name_diff(customer_name, watchlist_name)
    
    html_parts = []
    for tag, text in diff:
        if tag == 'equal':
            html_parts.append(f'<span style="color: green;">{text}</span>')
        elif tag == 'replace':
            html_parts.append(f'<span style="background-color: #ffcccc; font-weight: bold;">{text}</span>')
        elif tag == 'delete':
            html_parts.append(f'<span style="background-color: #ffcccc; text-decoration: line-through;">{text}</span>')
    
    return ''.join(html_parts)


def load_sample_data():
    """Load sample customer and watchlist data."""
    customers = pd.DataFrame({
        'name': [
            'John Michael Smith',
            'Mohammed Ali Hassan',
            'Vladimir Putin',
            'Maria Garcia Lopez',
            'Chen Wei',
            'Ahmed Mohamed',
            'Sarah Johnson',
            'Kim Jong Un',
            'Carlos Sanchez',
            'Anna Ivanova'
        ],
        'country': [
            'USA',
            'UAE',
            'Russia',
            'Spain',
            'China',
            'Egypt',
            'UK',
            'North Korea',
            'Mexico',
            'Russia'
        ]
    })
    
    watchlist = pd.DataFrame({
        'name': [
            'Vladimir Vladimirovich Putin',
            'Kim Jong-Un',
            'Mohammad Ali Hasan',
            'Carlos Sanchez Rodriguez',
            'Ahmed Mohammed',
            'Viktor Bout',
            'Osama Bin Laden',
            'Pablo Escobar',
            'El Chapo Guzman',
            'Ivan Petrov'
        ],
        'country': [
            'Russia',
            'North Korea',
            'UAE',
            'Colombia',
            'Syria',
            'Russia',
            'Saudi Arabia',
            'Colombia',
            'Mexico',
            'Russia'
        ]
    })
    
    return customers, watchlist


def main():
    st.title("Name Screening Engine for KYC/AML")
    st.write("Fuzzy matching tool for sanctions and watchlist screening")
    
    # Sidebar configuration
    st.sidebar.header("Configuration")
    
    use_embeddings = st.sidebar.checkbox(
        "Use AI Embeddings",
        value=True,
        help="Enable semantic similarity using sentence transformers"
    )
    
    st.sidebar.subheader("Similarity Thresholds")
    threshold_match = st.sidebar.slider(
        "Definite Match Threshold",
        min_value=0.0,
        max_value=100.0,
        value=85.0,
        step=1.0,
        help="Scores above this are classified as MATCH"
    )
    
    threshold_possible = st.sidebar.slider(
        "Possible Match Threshold",
        min_value=0.0,
        max_value=threshold_match,
        value=70.0,
        step=1.0,
        help="Scores above this are classified as POSSIBLE MATCH"
    )
    
    # Initialize engine
    if 'engine' not in st.session_state or st.session_state.get('use_embeddings') != use_embeddings:
        with st.spinner("Initializing matching engine..."):
            st.session_state.engine = NameScreeningEngine(use_embeddings=use_embeddings)
            st.session_state.use_embeddings = use_embeddings
    
    engine = st.session_state.engine
    
    # File upload section
    st.header("1. Upload Data Files")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Customer List")
        customer_file = st.file_uploader(
            "Upload customer CSV/Excel (columns: name, country)",
            type=['csv', 'xlsx'],
            key='customer'
        )
        
        if st.button("Load Sample Customer Data"):
            customers_df, _ = load_sample_data()
            st.session_state.customers_df = customers_df
            st.success(f"Loaded {len(customers_df)} sample customers")
    
    with col2:
        st.subheader("Watchlist")
        watchlist_file = st.file_uploader(
            "Upload watchlist CSV/Excel (columns: name, country)",
            type=['csv', 'xlsx'],
            key='watchlist'
        )
        
        if st.button("Load Sample Watchlist Data"):
            _, watchlist_df = load_sample_data()
            st.session_state.watchlist_df = watchlist_df
            st.success(f"Loaded {len(watchlist_df)} sample watchlist entries")
    
    # Load uploaded files
    if customer_file is not None:
        try:
            if customer_file.name.endswith('.csv'):
                st.session_state.customers_df = pd.read_csv(customer_file)
            else:
                st.session_state.customers_df = pd.read_excel(customer_file)
            st.success(f"Loaded {len(st.session_state.customers_df)} customers")
        except Exception as e:
            st.error(f"Error loading customer file: {str(e)}")
    
    if watchlist_file is not None:
        try:
            if watchlist_file.name.endswith('.csv'):
                st.session_state.watchlist_df = pd.read_csv(watchlist_file)
            else:
                st.session_state.watchlist_df = pd.read_excel(watchlist_file)
            st.success(f"Loaded {len(st.session_state.watchlist_df)} watchlist entries")
        except Exception as e:
            st.error(f"Error loading watchlist file: {str(e)}")
    
    # Display loaded data
    if 'customers_df' in st.session_state and 'watchlist_df' in st.session_state:
        st.header("2. Review Loaded Data")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(f"Customers ({len(st.session_state.customers_df)})")
            st.dataframe(st.session_state.customers_df, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader(f"Watchlist ({len(st.session_state.watchlist_df)})")
            st.dataframe(st.session_state.watchlist_df, use_container_width=True, hide_index=True)
        
        # Run screening
        st.header("3. Run Screening")
        
        if st.button("Screen Customers Against Watchlist", type="primary"):
            with st.spinner("Running name screening..."):
                results_df = engine.screen_customers(
                    st.session_state.customers_df,
                    st.session_state.watchlist_df,
                    threshold_match=threshold_match,
                    threshold_possible=threshold_possible
                )
                st.session_state.results_df = results_df
                st.success("Screening complete!")
        
        # Display results
        if 'results_df' in st.session_state and not st.session_state.results_df.empty:
            st.header("4. Screening Results")
            
            results_df = st.session_state.results_df
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                total = len(results_df)
                st.metric("Total Screened", total)
            
            with col2:
                matches = len(results_df[results_df['classification'] == 'MATCH'])
                st.metric("Definite Matches", matches)
            
            with col3:
                possible = len(results_df[results_df['classification'] == 'POSSIBLE MATCH'])
                st.metric("Possible Matches", possible)
            
            with col4:
                no_match = len(results_df[results_df['classification'] == 'NO MATCH'])
                st.metric("No Matches", no_match)
            
            # Filter results
            st.subheader("Filter Results")
            filter_option = st.selectbox(
                "Show:",
                ["All Results", "MATCH Only", "POSSIBLE MATCH Only", "MATCH + POSSIBLE MATCH", "NO MATCH Only"]
            )
            
            if filter_option == "MATCH Only":
                filtered_df = results_df[results_df['classification'] == 'MATCH']
            elif filter_option == "POSSIBLE MATCH Only":
                filtered_df = results_df[results_df['classification'] == 'POSSIBLE MATCH']
            elif filter_option == "MATCH + POSSIBLE MATCH":
                filtered_df = results_df[results_df['classification'].isin(['MATCH', 'POSSIBLE MATCH'])]
            elif filter_option == "NO MATCH Only":
                filtered_df = results_df[results_df['classification'] == 'NO MATCH']
            else:
                filtered_df = results_df
            
            # Sort by similarity score
            filtered_df = filtered_df.sort_values('similarity_score', ascending=False)
            
            st.subheader(f"Detailed Results ({len(filtered_df)} records)")
            
            # Display each result with highlighting
            for idx, row in filtered_df.iterrows():
                classification = row['classification']
                
                if classification == 'MATCH':
                    color = "#ffcccc"
                    text_color = "#cc0000"
                elif classification == 'POSSIBLE MATCH':
                    color = "#fff4cc"
                    text_color = "#cc8800"
                else:
                    color = "#ccffcc"
                    text_color = "#008800"
                
                with st.container():
                    st.markdown(
                        f"""
                        <div style="border: 2px solid {text_color}; border-radius: 5px; padding: 15px; margin-bottom: 15px; background-color: {color};">
                            <h4 style="margin: 0 0 10px 0; color: {text_color};">{classification} (Score: {row['similarity_score']}%)</h4>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Customer:**")
                        st.write(f"Name: {row['customer_name']}")
                        st.write(f"Country: {row['customer_country']}")
                    
                    with col2:
                        st.write("**Watchlist Entry:**")
                        st.write(f"Name: {row['watchlist_name']}")
                        st.write(f"Country: {row['watchlist_country']}")
                    
                    # Highlight differences
                    st.write("**Name Comparison:**")
                    highlighted = highlight_differences(
                        row['customer_name'],
                        row['watchlist_name'],
                        engine
                    )
                    st.markdown(
                        f"<div style='font-size: 16px; padding: 10px; background-color: white; border-radius: 3px;'>"
                        f"Customer: {highlighted}<br>"
                        f"Watchlist: {engine.normalize_name(row['watchlist_name'])}"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
                    st.write("")
            
            # Export results
            st.header("5. Export Results")
            
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="Download Results as CSV",
                data=csv,
                file_name="screening_results.csv",
                mime="text/csv"
            )
    
    else:
        st.info("Please upload or load sample data to begin screening.")
    
    # Information section
    st.sidebar.markdown("---")
    st.sidebar.subheader("About")
    st.sidebar.write(
        "This tool uses advanced fuzzy matching algorithms including:\n\n"
        "- Levenshtein distance\n"
        "- Token-based matching\n"
        "- AI semantic embeddings\n\n"
        "Designed for KYC/AML compliance screening."
    )


if __name__ == "__main__":
    main()

