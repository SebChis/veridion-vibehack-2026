import streamlit as st
import pandas as pd
import time
from data_processing import parse_address, parse_naics, deduplicate_companies, combine_text
from filtering import StructuredFilter, parse_query, apply_filters_with_relaxation
from search_engine import BM25Search, CompressedSemanticSearch, CrossEncoderReranker, Fusion

# ----------------------------------------------------------------------
# 1. Load data and initialize components (cached)
# ----------------------------------------------------------------------
@st.cache_resource
def load_data_and_models():
    # Load dataset
    df = pd.read_json("companies.txt", lines=True)
    
    # Process data using our imported functions
    df['country'] = df['address'].apply(parse_address)
    df['primary_naics'] = df['primary_naics'].apply(parse_naics)
    df['secondary_naics'] = df['secondary_naics'].apply(parse_naics)
    df = deduplicate_companies(df)
    df['full_text_for_embedding'] = df.apply(combine_text, axis=1)
    
    # Generate Unique IDs
    df['id'] = df['website'].fillna('').astype(str) + '_' + df['operational_name'].fillna('').astype(str)
    df['id'] = df.apply(lambda row: row['id'] if row['id'].strip() else str(row.name), axis=1)
    
    companies = df.to_dict(orient='records')

    # Initialize Engine Components
    bm25 = BM25Search(companies)
    semantic = CompressedSemanticSearch(companies, compress_dim=128, use_ivf=True, nlist=1000, nprobe=10)
    reranker = CrossEncoderReranker(companies)
    structured_filter = StructuredFilter(companies, use_bitmap=True)

    return companies, bm25, semantic, reranker, structured_filter

# ----------------------------------------------------------------------
# 2. Streamlit UI Layout
# ----------------------------------------------------------------------
st.set_page_config(page_title="Company Search Engine", layout="wide")

st.markdown("""
<style>
    .main-header { font-size: 3rem; font-weight: 600; color: #2c3e50; text-align: center; margin-bottom: 0.5rem; }
    .sub-header { font-size: 1.2rem; color: #34495e; text-align: center; margin-bottom: 2rem; }
    .search-box { background-color: #f8f9fa; padding: 1.5rem; border-radius: 10px; border: 1px solid #e9ecef; margin-bottom: 2rem; }
    .result-table { background-color: white; border-radius: 10px; padding: 1rem; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
    .badge { display: inline-block; padding: 0.25rem 0.75rem; border-radius: 20px; font-size: 0.85rem; font-weight: 500; margin-right: 0.5rem; margin-bottom: 0.5rem; }
    .badge-country { background-color: #3498db20; color: #2980b9; border: 1px solid #3498db; }
    .badge-industry { background-color: #2ecc7120; color: #27ae60; border: 1px solid #2ecc71; }
    .badge-public { background-color: #f1c40f20; color: #f39c12; border: 1px solid #f1c40f; }
    .stButton>button { background-color: #3498db; color: white; font-weight: 500; border-radius: 8px; border: none; padding: 0.5rem 2rem; transition: all 0.2s; }
    .stButton>button:hover { background-color: #2980b9; color: white; box-shadow: 0 2px 5px rgba(0,0,0,0.2); }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🔍 Company Search Engine</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Hello! I am here to help you find the perfect companies. Just type your query below.</div>', unsafe_allow_html=True)

with st.spinner("Loading data and models – this may take a few minutes the first time..."):
    companies, bm25, semantic, reranker, structured_filter = load_data_and_models()

with st.container():
    st.markdown('<div class="search-box">', unsafe_allow_html=True)
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input("", placeholder="e.g., Logistic companies in Romania with more than 100 employees", label_visibility="collapsed")
    with col2:
        search_button = st.button("🔍 Search", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

if search_button and query:
    with st.spinner("Searching..."):
        start_time = time.perf_counter()

        filter_kwargs = parse_query(query)
        bm25_results = bm25.search(query, top_k=200)
        sem_results = semantic.search(query, top_k=200)
        bm25_f, sem_f = apply_filters_with_relaxation(structured_filter, filter_kwargs, bm25_results, sem_results)
        fused = Fusion.reciprocal_rank_fusion([bm25_f, sem_f], k=60, top_n=100)
        final = reranker.rerank(query, fused, top_n=10)

        elapsed = time.perf_counter() - start_time

        if filter_kwargs:
            badge_html = '<div style="margin-bottom: 1rem;">'
            for k, v in filter_kwargs.items():
                if k == 'country': badge_html += f'<span class="badge badge-country">🌍 {k}: {v}</span>'
                elif k == 'is_public': badge_html += f'<span class="badge badge-public">🏢 {k}: {"public" if v else "private"}</span>'
                elif k in ['business_models', 'target_markets', 'core_offerings']:
                    if isinstance(v, list):
                        for item in v: badge_html += f'<span class="badge badge-industry">🏷️ {item}</span>'
                else: badge_html += f'<span class="badge badge-industry">{k}: {v}</span>'
            badge_html += '</div>'
            st.markdown(badge_html, unsafe_allow_html=True)

        st.markdown(f"⏱️ Found results in **{elapsed:.2f} seconds**")

        if not final:
            st.warning("No results found. Try broadening your query.")
        else:
            results_data = []
            for rank, (cid, _) in enumerate(final, 1):
                company = reranker.company_dict.get(cid, {})
                desc = company.get('description', '')
                results_data.append({
                    "Rank": rank,
                    "Company": company.get('operational_name', 'Unknown'),
                    "Country": company.get('country', 'N/A'),
                    "Description": desc[:200] + "..." if len(desc) > 200 else desc
                })
            
            st.markdown('<div class="result-table">', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(results_data), use_container_width=True, hide_index=True)
            st.markdown('</div>', unsafe_allow_html=True)