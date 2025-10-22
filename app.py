# =============================================================================
# LG Bundle Booster Dashboard - Main Application
# =============================================================================
# Purpose: Interactive dashboard for product bundle recommendations
# Author: LG Electronics
# Last Modified: 2025
# =============================================================================

# -----------------------------------------------------------------------------
# Section 1: Initial Setup and Imports
# -----------------------------------------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import json
import os
from openai import OpenAI
import re
from pathlib import Path
from dotenv import load_dotenv

# ⭐ CRITICAL: Load .env BEFORE any other code
print("\n" + "="*80)
print("🔧 ENVIRONMENT SETUP")
print("="*80)

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.absolute()
ENV_PATH = SCRIPT_DIR / '.env'

print(f"📂 Script directory: {SCRIPT_DIR}")
print(f"📄 Looking for .env at: {ENV_PATH}")

if ENV_PATH.exists():
    print(f"✅ .env file found!")
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    print(f"✅ .env loaded")
else:
    print(f"❌ .env file NOT found at {ENV_PATH}")
    print(f"   Please create .env file with your API keys")

# ⭐ Verify environment variables AFTER loading
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
# api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
# chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5")
# embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")
api_key = os.getenv('AZURE_OPENAI_API_KEY')

api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2025-04-01-preview")
chat_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4.1")
embed_deployment = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT", "text-embedding-3-large")

print(f"\n📊 Environment Variables Status:")
print(f"   AZURE_OPENAI_ENDPOINT: {'✅ SET' if endpoint else '❌ NOT SET'}")
print(f"   AZURE_OPENAI_API_KEY: {'✅ SET (' + api_key[:20] + '...)' if api_key else '❌ NOT SET'}")
print(f"   AZURE_OPENAI_API_VERSION: {api_version}")
print(f"   AZURE_OPENAI_CHAT_DEPLOYMENT: {chat_deployment}")
print(f"   AZURE_OPENAI_EMBED_DEPLOYMENT: {embed_deployment}")
print("="*80 + "\n")

# Import RAG modules AFTER environment is loaded
try:
    from lg_rag_pipeline import (        
        generate_rag_category_insights,
        generate_rag_product_insights,
        generate_rag_bundle_insights,
        format_ai_insights_html,
        create_or_load_vectorstore
    )
    RAG_AVAILABLE = True
    print("✅ RAG functions imported successfully\n")
except ImportError as e:
    print(f"⚠️ RAG Import Error: {str(e)}\n")
    RAG_AVAILABLE = False    
    generate_rag_category_insights = None
    generate_rag_product_insights = None
    generate_rag_bundle_insights = None
    format_ai_insights_html = None
    create_or_load_vectorstore = None

print("="*80)
print("🚀 STARTING DASHBOARD")
print("="*80 + "\n")

# -----------------------------------------------------------------------------
# Section 2: Page Configuration and Styling
# -----------------------------------------------------------------------------
# Purpose: Streamlit page settings and global UI styling
# Modification Guide:
#   - page_title: Change browser tab title
#   - layout: "wide" or "centered"
#   - CSS styles: Modify .main-header, .section-header, .product-card, etc.
#   - Colors: Change #A50034 (LG Red), #2C3E50 (Dark Gray), etc.
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="LG Bundle Booster Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Main header style */
    .main-header {
        font-size: 4.5rem;
        font-weight: bold;
        color: #A50034;
        margin-bottom: 0.5rem;
    }
    
    /* Section header style */
    .section-header {
        font-size: 2.2rem;
        font-weight: bold;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* Product card style (unified) */
    .product-card {
        border: 2px solid #e0e0e0;
        border-radius: 10px;
        padding: 15px;
        margin: 10px 0;
        background: white;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        font-size: 1.2rem;
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    
    .product-card h3 {
        font-size: 1.5rem;
        margin-bottom: 10px;
    }
    
    .product-card p {
        font-size: 1.2rem;
        margin: 4px 0;
        line-height: 1.3;
    }
    
    .product-card hr {
        margin: 15px 0;
        border: none;
        border-top: 1px solid #e0e0e0;
    }
    
    /* Product card with image container (unified) */
    .product-container {
        display: flex;
        gap: 10px;
        align-items: stretch;
        min-height: 400px;
    }
    
    .product-info {
        flex: 1;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    
    .product-image {
        flex: 1;
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 10px;
    }
    
    .product-image img {
        max-width: 100%;
        max-height: 400px;
        object-fit: contain;
    }
    
    /* AI Summary box style */
    .ai-summary {
        background: #f8f9fa;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        line-height: 1.6;
    }
    
    .ai-summary h3 {
        font-size: 1.4rem;
        font-weight: 700;
        color: #2C3E50;
        margin-bottom: 15px;
        padding-bottom: 10px;
        border-bottom: 2px solid #dee2e6;
    }
    
    .ai-summary-section {
        font-size: 1.1rem;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 8px;
        color: #495057;
    }
    
    .ai-summary-content {
        color: #6c757d;
        font-size: 1.0rem;
        line-height: 1.5;
        margin: 6px 0 6px 12px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Section 3: Language Settings (English Only)
# -----------------------------------------------------------------------------
# Purpose: Provide UI labels for the application
# Modification Guide:
#   - Add new UI labels: Add to TRANSLATIONS dictionary
# -----------------------------------------------------------------------------

# UI Labels (English only)
TRANSLATIONS = {
    'title': '🚀LG Bundle Booster Dashboard',
    'region': 'Region',
    'country': 'Country',
    'base_company': 'Company',
    'base_division': 'Division',
    'base_product': 'Base Product',
    'company': 'Company',
    'division': 'Division',
    'product': 'Product',
    'asp': 'ASP',
    'marginal_profit': 'Marginal Profit',
    'coi': 'COI',
    'choose_products': 'Choose products for bundle',
    'selected_bundle': 'Selected Bundle Products',
    'no_results': 'No results',
    'product_analysis': 'Product Analysis',
    'select_base_product': 'Select Base Product',
    'category_filter': 'Category Filter',
    'all_categories': 'All Categories',
    'recommended_models': 'Recommended Models',
    'select_recommended_model': 'Select Recommended Model'
}

# Region names
REGION_NAMES = {
    'All': 'All', 
    'Asia': 'Asia', 
    'Europe': 'Europe', 
    'LATAM': 'LATAM',
    'Middle East & Africa': 'Middle East & Africa', 
    'North America': 'North America', 
    'Russia': 'CIS'
}

# Country names
COUNTRY_NAMES = {
    'All': 'All', 
    'Australia': 'Australia', 
    'Austria': 'Austria', 
    'Brazil': 'Brazil',
    'Canada': 'Canada', 
    'Chile': 'Chile', 
    'China': 'China', 
    'Colombia': 'Colombia',
    'Egypt': 'Egypt', 
    'France': 'France', 
    'Germany': 'Germany', 
    'Hong Kong': 'Hong Kong',
    'Hungary': 'Hungary', 
    'India': 'India', 
    'Italy': 'Italy', 
    'Japan': 'Japan',
    'Kazakhstan': 'Kazakhstan', 
    'Korea': 'South Korea', 
    'Malaysia': 'Malaysia', 
    'Mexico': 'Mexico',
    'Morocco': 'Morocco', 
    'Netherlands': 'Netherlands', 
    'Panama': 'Panama', 
    'Peru': 'Peru',
    'Philippines': 'Philippines', 
    'Portugal': 'Portugal', 
    'Singapore': 'Singapore',
    'South Africa': 'South Africa', 
    'Spain': 'Spain', 
    'Sweden': 'Sweden', 
    'Taiwan': 'Taiwan',
    'Thailand': 'Thailand', 
    'Turkey': 'Turkey', 
    'UK': 'UK', 
    'US': 'US', 
    'Vietnam': 'Vietnam'
}

# -----------------------------------------------------------------------------
# Section 4: Session State and Common Utilities
# -----------------------------------------------------------------------------
# Purpose: Manage user session data and define common helper functions
# Modification Guide:
#   - Add new session variable: Use if 'new_var' not in st.session_state pattern
#   - Common functions: Define utility functions used across multiple sections
# -----------------------------------------------------------------------------

# Initialize session state (must be at the top)
if 'selected_pair' not in st.session_state:
    st.session_state['selected_pair'] = None
if 'selected_products_from_chart' not in st.session_state:
    st.session_state['selected_products_from_chart'] = []
if 'last_base_model_for_selection' not in st.session_state:
    st.session_state['last_base_model_for_selection'] = None
if 'target_margin' not in st.session_state:
    st.session_state['target_margin'] = 30.0
if 'price_elasticity' not in st.session_state:
    st.session_state['price_elasticity'] = 0.4
if 'last_selected_model' not in st.session_state:
    st.session_state['last_selected_model'] = None
if 'mp_threshold' not in st.session_state:
    st.session_state['mp_threshold'] = 0.0
if 'lift_conf_threshold' not in st.session_state:
    st.session_state['lift_conf_threshold'] = 1.5

# Common utility functions
def format_percentage_with_sign(value, show_triangle=True):
    """
    Format percentage value with sign (red color + small empty triangle for negative)
    
    Args:
        value: Ratio value in 0-1 range (e.g., 0.05 = 5%)
        show_triangle: Whether to show triangle for negative values
    
    Returns:
        HTML formatted string
    """
    if value < 0:
        triangle = "<span style='font-size: 0.8em;'>△</span>" if show_triangle else ""
        return f"<span style='color: red;'>{triangle}{abs(value):.1%}</span>"
    else:
        return f"{value:.1%}"

def convert_to_percent(value):
    """
    Convert value in 0-1 or 0-100 range to percentage unit
    
    Args:
        value: Numeric value to convert
    
    Returns:
        Percentage number in 0-100 range
    """
    if pd.isna(value):
        return 0.0
    
    try:
        val = float(value)
        if val > 1:
            return val
        else:
            return val * 100
    except:
        return 0.0

# -----------------------------------------------------------------------------
# Section 5: Data Loading Functions
# -----------------------------------------------------------------------------
# Purpose: Load data from CSV files with caching
# Modification Guide:
#   - Change file path: Modify pd.read_csv() argument
#   - Add new data source: Use @st.cache_data decorator
#   - Column name mapping: Add rename() method
#   - Data validation: Add logic in try-except block
# 
# Required files:
#   - model_image_us.csv: Product image URLs
#   - model_profit_GA.csv: Trend data
#   - Association_master_US.csv: Association rules
# -----------------------------------------------------------------------------

@st.cache_data
def load_image_data():
    """
    Load product image URLs and create lookup dictionary
    
    Returns:
        Dictionary mapping model code (uppercase) to image URL
    
    File structure:
        - Model_Code: Product identifier
        - Model_Image: Product image URL
    
    Processing:
        - Normalize model codes to uppercase
        - Filter valid URLs only (starts with http, length > 10)
    """
    try:
        img_df = pd.read_csv("model_image_us.csv")
        image_dict = {}
        for _, row in img_df.iterrows():
            model_code = str(row['Model_Code']).strip().upper()
            image_url = str(row['Model_Image']).strip()
            if pd.notna(image_url) and image_url.startswith('http') and len(image_url) > 10:
                image_dict[model_code] = image_url
        return image_dict
    except Exception as e:
        print(f"⚠️ Image data loading failed: {str(e)}")
        return {}

@st.cache_data
def load_association_rules():
    """
    Load association rules master data (Association_master_US.csv)
    
    Returns:
        DataFrame containing category-level association patterns
    
    File structure:
        - Analysis_Target: 'Global', 'Region', 'Country'
        - Target_Value: Region or Country name
        - Analysis_Type: Analysis level (Lv1→Lv1 ~ Lv4→Lv4)
        - Base_Lv1~Base_Lv4: Base category hierarchy
        - Rec_Lv1~Rec_Lv4: Recommended category hierarchy
        - Base_Model, Rec_Model: Product model names
        - Lift, Confidence, Support: Association metrics
        - Lift_Conf_Score: Lift × Confidence
    
    Processing:
        - Strip whitespace from column names
        - Check existence of required columns
    """
    try:
        assoc_df = pd.read_csv("Association_master_US.csv")
        
        # Clean column names
        assoc_df.columns = assoc_df.columns.str.strip()
        
        # Check required columns
        required_cols = ['Analysis_Target', 'Lift', 'Confidence']
        missing_cols = [col for col in required_cols if col not in assoc_df.columns]
        
        if missing_cols:
            print(f"⚠️ Missing columns in Association_master_US.csv: {missing_cols}")
            return pd.DataFrame()
        
        print(f"✅ Loaded {len(assoc_df)} association rules")
        return assoc_df
        
    except Exception as e:
        print(f"❌ Error loading Association_master_US.csv: {str(e)}")
        return pd.DataFrame()

@st.cache_data
def load_trend_data():
    """
    Load product historical trend data
    
    Returns:
        DataFrame containing time-series product performance
    
    File structure:
        - Model: Product identifier
        - YYYYMM: Period
        - Order_Qty, Sales Qty: Quantity metrics
        - Net Sales, Marginal Profit: Financial metrics
        - PDP: Product detail page views (traffic)
    
    Processing:
        - Strip whitespace from column names
        - Return empty DataFrame on error without stopping
    """
    try:
        trend_df = pd.read_csv("model_profit_GA.csv")
        trend_df.columns = trend_df.columns.str.strip()
        print(f"✅ Loaded trend data: {len(trend_df)} rows")
        return trend_df
    except Exception as e:
        print(f"⚠️ Trend data loading failed: {str(e)}")
        return pd.DataFrame()

# Execute data loading
print("\n" + "="*50)
print("📂 Loading data files...")
print("="*50)

image_dict = load_image_data()
trend_df = load_trend_data()
assoc_df = load_association_rules()

print(f"📊 Data loading summary:")
print(f"  - Images: {len(image_dict)} products")
print(f"  - Trends: {len(trend_df)} records")
print(f"  - Association rules: {len(assoc_df)} rules")
print("="*50 + "\n")

# Stop if data loading fails
if assoc_df.empty:
    st.warning("⚠️ Failed to load Association_master_US.csv")
    st.stop()

# -----------------------------------------------------------------------------
# Section 6: AI Analysis Setup - FAST LOADING WITH CACHE
# -----------------------------------------------------------------------------

# Assign UI labels directly
t = TRANSLATIONS

# Main title
st.markdown(f"<h1 class='main-header'>{t['title']}</h1>", unsafe_allow_html=True)

st.markdown("---")

# AI toggle switch
col_toggle, col_space = st.columns([1, 3])

with col_toggle:
    show_all_ai = st.toggle(
        "🤖 Enable AI Analysis",
        value=True,
        help="Turn on/off AI-powered insights across all sections"
    )
    
    if show_all_ai:
        st.success("✅ AI Analysis Active")
    else:
        st.info("💤 AI Analysis Disabled")

st.markdown("---")

# Initialize Azure OpenAI client and Vector Store
client = None

if show_all_ai:
    api_key = os.getenv('AZURE_OPENAI_API_KEY')
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    
    if not api_key or not endpoint:
        st.warning("⚠️ Azure OpenAI API credentials not found in .env file")
        st.info("💡 To enable AI features, add API credentials to `.env`")
        client = None
        show_all_ai = False
    else:
        try:
            # Create Azure OpenAI client
            from openai import AzureOpenAI
            
            client = AzureOpenAI(
                api_key=api_key,
                api_version=api_version,
                azure_endpoint=endpoint
            )
            
            # ⭐ Vector Store 초기화 - 한 번만 실행됨 (session_state에 캐시)
            if 'vectorstore' not in st.session_state:
                # 초기화 시작 메시지
                init_container = st.container()
                
                with init_container:
                    st.info("📄 First-time AI initialization... (this takes ~90 seconds, only once)")
                    
                    # 실시간 진행 상황 표시
                    status_placeholder = st.empty()
                    progress_bar = st.progress(0)
                    
                    # Vector Store 생성
                    import time
                    start_time = time.time()
                    
                    status_placeholder.text("🔧 Loading CSV and filtering data...")
                    progress_bar.progress(10)
                    
                    vectorstore = create_or_load_vectorstore(
                        csv_path="Association_master_US.csv",
                        api_key=api_key,
                        endpoint=endpoint,
                        api_version=api_version,
                        embed_deployment=embed_deployment
                    )
                    
                    if vectorstore:
                        st.session_state.vectorstore = vectorstore
                        elapsed = time.time() - start_time
                        
                        # 완료 메시지
                        progress_bar.progress(100)
                        status_placeholder.empty()
                        progress_bar.empty()
                        
                        st.success(f"✅ Vector Store Ready! ({vectorstore._collection.count():,} documents, {elapsed:.1f}s)")
                    else:
                        progress_bar.empty()
                        status_placeholder.empty()
                        st.error("❌ Vector Store initialization failed")
                        client = None
                        show_all_ai = False
            else:
                # ⭐ 이미 초기화됨 - 즉시 표시 (0.1초)
                vs_count = st.session_state.vectorstore._collection.count()
                st.success(f"✅ Vector Store Ready! ({vs_count:,} documents)")
            
        except Exception as e:
            st.error(f"❌ Azure OpenAI initialization error: {str(e)}")
            import traceback
            with st.expander("🔍 Error Details"):
                st.code(traceback.format_exc())
            client = None
            show_all_ai = False
else:
    # AI disabled state
    client = None
    st.info("💡 Enable AI toggle above to see AI-powered insights")

st.markdown("---")

# -----------------------------------------------------------------------------
# Section 7: Utility Functions
# -----------------------------------------------------------------------------
# Purpose: Data processing and visualization helper functions
# Modification Guide:
#   - Add new functions with clear docstrings
#   - Follow single responsibility principle
#   - Use type hints (recommended)
# -----------------------------------------------------------------------------

def get_product_image(model_code, image_dict):
    """
    Get product image URL from dictionary
    
    Args:
        model_code: Product model identifier
        image_dict: Dictionary mapping model codes to image URLs
    
    Returns:
        Image URL string or None (if not found)
    
    Processing:
        - Normalize model code to uppercase for search
    """
    if not model_code or not image_dict:
        return None
    normalized_model = str(model_code).strip().upper()
    return image_dict.get(normalized_model)

def calculate_profit_metrics(base_product, recommended_products):
    """
    Calculate combined profit metrics for product bundle
    
    Args:
        base_product: Dictionary/Series with base product financial data
        recommended_products: List of dictionaries with recommended product data
    
    Returns:
        Dictionary containing:
            - combined_margin: Total marginal profit amount
            - combined_operating_margin: Operating margin percentage (%)
            - combined_sales: Total net sales
    
    Calculation:
        - Total margin = Base product margin + Sum of recommended products margins
        - Operating margin = (Total operating profit / Total sales) × 100
    """
    base_margin = base_product.get('Marginal_Profit', 0)
    base_operating = base_product.get('Operating_Income', 0)
    base_sales = base_product.get('Net_Sales', 0)
    
    total_rec_margin = sum(p.get('Marginal_Profit', 0) for p in recommended_products)
    total_rec_operating = sum(p.get('Operating_Income', 0) for p in recommended_products)
    total_rec_sales = sum(p.get('Net_Sales', 0) for p in recommended_products)
    
    combined_margin = base_margin + total_rec_margin
    combined_operating = base_operating + total_rec_operating
    combined_sales = base_sales + total_rec_sales
    
    combined_operating_margin = (combined_operating / combined_sales * 100) if combined_sales > 0 else 0
    
    return {
        'combined_margin': combined_margin,
        'combined_operating_margin': combined_operating_margin,
        'combined_sales': combined_sales
    }

def get_top_associated_categories(base_category, assoc_df, selected_store, selected_region, category_level='LV4', top_n=10):
    """
    Get top associated categories for given base category from association rules
    (Modified to match Association_master.csv structure)
    
    Args:
        base_category: Starting association category
        assoc_df: DataFrame with association rules (Association_master.csv)
        selected_store: Country filter
        selected_region: Region filter
        category_level: Category level ('LV1', 'LV2', 'LV3', 'LV4')
        top_n: Number of top associations to return
    
    Returns:
        List of category pairs ranked by Lift metric
        Each item: {'antecedent', 'consequent', 'lift', 'confidence'}
    
    Processing:
        1. Filter association rules by region/country
        2. Find rules matching base category
        3. Sort by Lift in descending order
        4. Return top N items
    """
    if assoc_df.empty or not base_category:
        return []
    
    # Column mapping by category level
    level_mapping = {
        'LV4': ('Base_Lv4', 'Rec_Lv4'),
        'LV3': ('Base_Lv3', 'Rec_Lv3'),
        'LV2': ('Base_Lv2', 'Rec_Lv2'),
        'LV1': ('Base_Lv1', 'Rec_Lv1')
    }
    
    # Extract numeric part from level (e.g., 'LV4 (Product Detail)' -> 'LV4')
    level_key = category_level.split()[0] if ' ' in category_level else category_level
    
    if level_key not in level_mapping:
        level_key = 'LV4'  # Default value
    
    base_col, rec_col = level_mapping[level_key]
    
    # Return empty list if required columns don't exist
    if base_col not in assoc_df.columns or rec_col not in assoc_df.columns:
        return []
    
    # Filter association rules by selected region/country
    filtered_assoc = assoc_df.copy()
    
    if selected_store != "All":
        # Country level data only
        filtered_assoc = filtered_assoc[
            (filtered_assoc['Analysis_Target'] == 'Country') &
            (filtered_assoc['Target_Value'] == selected_store)
        ]
    elif selected_region != "All":
        # Region level data only
        filtered_assoc = filtered_assoc[
            (filtered_assoc['Analysis_Target'] == 'Region') &
            (filtered_assoc['Target_Value'] == selected_region)
        ]
    else:
        # Global level data only
        filtered_assoc = filtered_assoc[
            filtered_assoc['Analysis_Target'] == 'Global'
        ]
    
    if len(filtered_assoc) == 0:
        return []
    
    # Find rules related to base category
    relevant_rules = filtered_assoc[
        filtered_assoc[base_col].str.upper() == str(base_category).upper()
    ].copy()
    
    if len(relevant_rules) == 0:
        return []
    
    # Sort by Lift
    relevant_rules = relevant_rules.sort_values('Lift', ascending=False)
    
    # Extract top categories
    top_categories = []
    for _, row in relevant_rules.head(top_n).iterrows():
        if pd.notna(row.get(rec_col)) and str(row[rec_col]).strip():
            top_categories.append({
                'antecedent': str(row[base_col]).strip(),
                'consequent': str(row[rec_col]).strip(),
                'lift': float(row['Lift']),
                'confidence': float(row['Confidence']) if pd.notna(row.get('Confidence')) else 0
            })
    
    return top_categories

def create_trend_chart(trend_data, model_name):
    """
    Create dual-axis trend chart for sales, margin, traffic, CVR
    Shows only last 12 months of data
    
    Args:
        trend_data: DataFrame with time-series metrics
        model_name: Product identifier for chart title
    
    Returns:
        Plotly figure object with 2-row subplot layout:
            - Row 1: Sales (bar) + MP% (line)
            - Row 2: Traffic (bar) + CVR% (line)
    
    Processing:
        1. Filter last 12 months
        2. Format month names ('24-Jan')
        3. CVR = (Order_Qty / PDP) × 100
        4. MP% = (Marginal Profit / Net Sales) × 100
        5. Auto-adjust axis ranges (20% margin space)
    """
    if len(trend_data) == 0:
        return None
    
    trend_data = trend_data.copy()
    trend_data = trend_data.sort_values('YYYYMM')
    
    # Filter last 12 months only
    if len(trend_data) > 12:
        trend_data = trend_data.tail(12)
    
    # Month name mapping
    month_map = {
        '01': 'Jan', '02': 'Feb', '03': 'Mar', '04': 'Apr',
        '05': 'May', '06': 'Jun', '07': 'Jul', '08': 'Aug',
        '09': 'Sep', '10': 'Oct', '11': 'Nov', '12': 'Dec'
    }
    trend_data['Month'] = trend_data['YYYYMM'].astype(str).apply(
        lambda x: f"'{x[2:4]}-{month_map.get(x[4:6], x[4:6])}"
    )
    
    # Check required columns
    if 'Order_Qty' not in trend_data.columns or 'PDP' not in trend_data.columns:
        return None
    
    # Convert to numeric and handle missing values
    trend_data['PDP'] = pd.to_numeric(trend_data['PDP'], errors='coerce').fillna(0)
    trend_data['Order_Qty'] = pd.to_numeric(trend_data['Order_Qty'], errors='coerce').fillna(0)
    trend_data['Sales Qty'] = pd.to_numeric(trend_data['Sales Qty'], errors='coerce').fillna(0)
    trend_data['Marginal Profit'] = pd.to_numeric(trend_data['Marginal Profit'], errors='coerce').fillna(0)
    trend_data['Net Sales'] = pd.to_numeric(trend_data['Net Sales'], errors='coerce').fillna(0)
    
    # Calculate CVR and MP percentage
    trend_data['CVR'] = 0.0
    trend_data['MP_pct'] = 0.0
    
    for idx in trend_data.index:
        pdp_val = float(trend_data.at[idx, 'PDP'])
        order_val = float(trend_data.at[idx, 'Order_Qty'])
        
        # Calculate CVR
        if pdp_val > 0:
            trend_data.at[idx, 'CVR'] = (order_val / pdp_val * 100)
        
        # Calculate MP percentage
        margin_val = float(trend_data.at[idx, 'Marginal Profit'])
        sales_val = float(trend_data.at[idx, 'Net Sales'])
        if sales_val > 0:
            trend_data.at[idx, 'MP_pct'] = (margin_val / sales_val * 100)
    
    # Prepare sales data
    trend_data['Sales_Qty'] = trend_data['Sales Qty']
    
    # Calculate axis ranges
    max_sales = trend_data['Sales_Qty'].max()
    min_sales = trend_data['Sales_Qty'].min()
    max_mp = trend_data['MP_pct'].max()
    min_mp = trend_data['MP_pct'].min()
    max_traffic = trend_data['PDP'].max()
    min_traffic = trend_data['PDP'].min()
    max_cvr = trend_data['CVR'].max()
    min_cvr = trend_data['CVR'].min()
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.5, 0.5],
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]]
    )
    
    # Row 1: Sales bar chart
    fig.add_trace(go.Bar(
        x=trend_data['Month'], y=trend_data['Sales_Qty'], name='Sales Qty',
        marker=dict(color='#3498DB', line=dict(width=0)),
        hovertemplate='Sales: %{y}<extra></extra>',
        width=0.4
    ), row=1, col=1, secondary_y=False)
    
    # Row 1: MP% line chart
    fig.add_trace(go.Scatter(
        x=trend_data['Month'], y=trend_data['MP_pct'], name='MP (%)',
        mode='lines+markers', line=dict(color='#F39C12', width=2),
        marker=dict(size=6),
        hovertemplate='MP: %{customdata}<extra></extra>',
        customdata=['△' + f"{abs(val):.1f}%" if val < 0 else f"{val:.1f}%" for val in trend_data['MP_pct']]
    ), row=1, col=1, secondary_y=True)
    
    # Row 2: Traffic bar chart
    fig.add_trace(go.Bar(
        x=trend_data['Month'], y=trend_data['PDP'], name='Traffic',
        marker=dict(color='#9B59B6', line=dict(width=0)),
        hovertemplate='Traffic: %{y:,}<extra></extra>',
        width=0.4
    ), row=2, col=1, secondary_y=False)
    
    # Row 2: CVR% line chart
    fig.add_trace(go.Scatter(
        x=trend_data['Month'], y=trend_data['CVR'], name='CVR (%)',
        mode='lines+markers', line=dict(color='#E74C3C', width=2),
        marker=dict(size=6),
        hovertemplate='CVR: %{y:.2f}%<extra></extra>'
    ), row=2, col=1, secondary_y=True)
    
    # Layout settings
    fig.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=20, b=40),
        showlegend=True,
        legend=dict(
            orientation="h", 
            yanchor="top", 
            y=1.08, 
            xanchor="center", 
            x=0.5,
            font=dict(size=20)
        ),
        hovermode='x unified',
        hoverlabel=dict(font_size=20),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)'
    )
    
    # X-axis settings
    fig.update_xaxes(showgrid=False, showticklabels=False, showline=False, row=1, col=1)
    fig.update_xaxes(
        showgrid=False, 
        showticklabels=True, 
        showline=False, 
        tickfont=dict(size=18, color='#000000'),
        row=2, col=1
    )
    
    # Y-axis range settings
    fig.update_yaxes(
        title="", 
        showticklabels=False, 
        showgrid=False,
        range=[min_sales - abs(max_sales) * 0.1 if max_sales > 0 else 0, max_sales * 1.2 if max_sales > 0 else 1],
        row=1, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title="", 
        showticklabels=False, 
        showgrid=False,
        range=[min_mp - abs(max_mp) * 0.1 if max_mp > 0 else 0, max_mp * 1.2 if max_mp > 0 else 1],
        row=1, col=1, secondary_y=True
    )
    fig.update_yaxes(
        title="", 
        showticklabels=False, 
        showgrid=False,
        range=[min_traffic - abs(max_traffic) * 0.1 if max_traffic > 0 else 0, max_traffic * 1.2 if max_traffic > 0 else 1],
        row=2, col=1, secondary_y=False
    )
    fig.update_yaxes(
        title="", 
        showticklabels=False, 
        showgrid=False,
        range=[min_cvr - abs(max_cvr) * 0.1 if max_cvr > 0 else 0, max_cvr * 1.2 if max_cvr > 0 else 1],
        row=2, col=1, secondary_y=True
    )
    
    return fig

# -----------------------------------------------------------------------------
# Section 8: Main UI - Sidebar
# -----------------------------------------------------------------------------
# Purpose: File upload and region filtering UI
# Modification Guide:
#   - Change default region/country: Modify default_region_index, default_store_index
#   - Add new filters: Copy selectbox pattern and add
#   - File upload types: Modify file_uploader type parameter
# -----------------------------------------------------------------------------

st.sidebar.markdown("---")

# Initialize available_assoc (full data before filtering)
available_assoc = assoc_df.copy()

# Region selection
regions = list(REGION_NAMES.keys())
default_region_index = regions.index("North America") if "North America" in regions else 0

selected_region = st.sidebar.selectbox(
    t['region'], 
    regions,
    index=default_region_index
)

# Country selection
if selected_region == "All":
    stores_raw = assoc_df[assoc_df['Analysis_Target'] == 'Country']['Target_Value'].unique().tolist()
else:
    # If region filter exists, show only countries in that region
    stores_raw = assoc_df[
        (assoc_df['Analysis_Target'] == 'Country') & 
        (assoc_df.get('Region', '') == selected_region) if 'Region' in assoc_df.columns 
        else assoc_df['Analysis_Target'] == 'Country'
    ]['Target_Value'].unique().tolist()

stores = ["All"] + sorted(stores_raw)
default_store_index = stores.index("US") if "US" in stores else 0

selected_store = st.sidebar.selectbox(
    t['country'], 
    stores,
    index=default_store_index
)

# Apply region/country filter
if selected_store != "All":
    available_assoc = available_assoc[
        (available_assoc['Analysis_Target'] == 'Country') &
        (available_assoc['Target_Value'] == selected_store)
    ]
elif selected_region != "All":
    available_assoc = available_assoc[
        (available_assoc['Analysis_Target'] == 'Region') &
        (available_assoc['Target_Value'] == selected_region)
    ]
else:
    available_assoc = available_assoc[
        available_assoc['Analysis_Target'] == 'Global'
    ]

st.sidebar.markdown("---")

# Base Product Filters
if 'Base_Company' in available_assoc.columns:
    base_company_list = ["All"] + sorted(available_assoc["Base_Company"].dropna().unique().tolist())
    selected_base_company = st.sidebar.selectbox(
        "Base Company", 
        base_company_list,
        key="base_company_filter"
    )
    if selected_base_company != "All":
        available_assoc = available_assoc[available_assoc["Base_Company"] == selected_base_company]
else:
    selected_base_company = "All"

if 'Base_Division' in available_assoc.columns:
    base_division_list = ["All"] + sorted(available_assoc["Base_Division"].dropna().unique().tolist())
    
    # Set HS as default
    default_division_index = base_division_list.index("HS") if "HS" in base_division_list else 0
    
    selected_base_division = st.sidebar.selectbox(
        "Base Division", 
        base_division_list,
        index=default_division_index,
        key="base_division_filter"
    )
    if selected_base_division != "All":
        available_assoc = available_assoc[available_assoc["Base_Division"] == selected_base_division]
else:
    selected_base_division = "All"

st.sidebar.markdown("---")

# Recommended Product Filters
if 'Rec_Company' in available_assoc.columns:
    rec_company_list = ["All"] + sorted(available_assoc["Rec_Company"].dropna().unique().tolist())
    selected_rec_company = st.sidebar.selectbox(
        "Rec. Company", 
        rec_company_list,
        key="rec_company_filter"
    )
    if selected_rec_company != "All":
        available_assoc = available_assoc[available_assoc["Rec_Company"] == selected_rec_company]
else:
    selected_rec_company = "All"

if 'Rec_Division' in available_assoc.columns:
    rec_division_list = ["All"] + sorted(available_assoc["Rec_Division"].dropna().unique().tolist())
    selected_rec_division = st.sidebar.selectbox(
        "Rec. Division", 
        rec_division_list,
        key="rec_division_filter"
    )
    if selected_rec_division != "All":
        available_assoc = available_assoc[available_assoc["Rec_Division"] == selected_rec_division]
else:
    selected_rec_division = "All"

# Final filtered data
df_filtered = available_assoc.copy()

print(f"\n📊 Filter applied:")
print(f"  - Region: {selected_region}")
print(f"  - Country: {selected_store}")
print(f"  - Base Company: {selected_base_company}")
print(f"  - Base Division: {selected_base_division}")
print(f"  - Rec Company: {selected_rec_company}")
print(f"  - Rec Division: {selected_rec_division}")
print(f"  - Filtered rules: {len(df_filtered)}")

st.sidebar.markdown("---")

# Maintain backward compatibility with existing variable names
selected_antecedent_company = selected_base_company
selected_antecedent_division = selected_base_division

# -----------------------------------------------------------------------------
# Section 9: Main UI - Category Association Overview
# -----------------------------------------------------------------------------
# Purpose: Display category-level association patterns with bubble chart
# Modification Guide:
#   - Change chart type: Modify px.scatter parameters
#   - Adjust filtering: Modify filtered_assoc logic
#   - Customize AI summary: Modify generate_rag_category_insights parameters
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Section 9: Main UI - Category Association Overview
# -----------------------------------------------------------------------------
# Purpose: Display category-level association patterns with bubble chart
# Modification Guide:
#   - Change chart type: Modify px.scatter parameters
#   - Adjust filtering: Modify filtered_assoc logic
#   - Customize AI summary: Modify generate_rag_category_insights parameters
# -----------------------------------------------------------------------------

st.markdown("<h2 style='font-size: 3.0rem; font-weight: bold; color: #1e3a8a; margin-bottom: 1.5rem;'>1. Category Association Overview</h2>", unsafe_allow_html=True)

try:
    assoc_file = "Association_master_US.csv"
    
    if os.path.exists(assoc_file):
        assoc_df_bubble = pd.read_csv(assoc_file, low_memory=False)
        assoc_df_bubble.columns = assoc_df_bubble.columns.str.strip()
        
        # Filter section - left 50%
        left_filter_col, right_empty_col = st.columns([1, 1])
        
        with left_filter_col:
            inner_col1, inner_col2 = st.columns([1, 1])
            
            # Category Level selection
            with inner_col1:
                st.markdown("<p style='font-size: 1.5rem; font-weight: 600; margin-bottom: 0.5rem;'>📌Category Level</p>", unsafe_allow_html=True)
                category_level = st.selectbox(
                    "Category Level",
                    options=["Product LV4", "Product LV3", "Product LV2", "Product LV1"],
                    index=0,
                    label_visibility="collapsed",
                    key="category_level_selector"
                )
            
            # Lift threshold slider
            with inner_col2:
                st.markdown("<p style='font-size: 1.5rem; font-weight: 600; margin-bottom: 0.5rem;'>📌Lift Threshold (exclude red range)</p>", unsafe_allow_html=True)
                
                if 'lift_threshold' not in st.session_state:
                    st.session_state.lift_threshold = 2.0
                
                lift_threshold = st.slider(
                    "Lift Threshold",
                    min_value=0.0,
                    max_value=5.0,
                    value=st.session_state.lift_threshold,
                    step=0.1,
                    label_visibility="collapsed",
                    key="lift_threshold_slider"
                )
                
                st.session_state.lift_threshold = lift_threshold
            
            # Exclude similar products option
            exclude_similar = st.checkbox(
                "Exclude similar products (same model, different size)",
                value=False,
                help="Filter associations between same product types with only size differences"
            )
        
        # Category level to Analysis_Type mapping
        level_to_analysis_type = {
            "Product LV4": "Lv4→Lv4",
            "Product LV3": "Lv3→Lv3",
            "Product LV2": "Lv2→Lv2",
            "Product LV1": "Lv1→Lv1"
        }
        
        analysis_type_filter = level_to_analysis_type[category_level]
        
        # Column mapping
        level_mapping = {
            "Product LV4": ('Base_Lv4', 'Rec_Lv4'),
            "Product LV3": ('Base_Lv3', 'Rec_Lv3'),
            "Product LV2": ('Base_Lv2', 'Rec_Lv2'),
            "Product LV1": ('Base_Lv1', 'Rec_Lv1')
        }
        
        ant_col, con_col = level_mapping[category_level]
        
        # Filter by region/country
        if selected_store != "All":
            filtered_assoc = assoc_df_bubble[
                (assoc_df_bubble['Analysis_Target'] == 'Country') &
                (assoc_df_bubble['Target_Value'] == selected_store) &
                (assoc_df_bubble['Analysis_Type'] == analysis_type_filter)
            ].copy()
            filter_label = selected_store
        elif selected_region != "All":
            filtered_assoc = assoc_df_bubble[
                (assoc_df_bubble['Analysis_Target'] == 'Region') &
                (assoc_df_bubble['Target_Value'] == selected_region) &
                (assoc_df_bubble['Analysis_Type'] == analysis_type_filter)
            ].copy()
            filter_label = selected_region
        else:
            filtered_assoc = assoc_df_bubble[
                (assoc_df_bubble['Analysis_Target'] == 'Global') &
                (assoc_df_bubble['Analysis_Type'] == analysis_type_filter)
            ].copy()
            filter_label = "Global"

        if selected_base_company != "All":
                filtered_assoc = filtered_assoc[filtered_assoc['Base_Company'] == selected_base_company]

        if selected_base_division != "All":
                filtered_assoc = filtered_assoc[filtered_assoc['Base_Division'] == selected_base_division]

        if selected_rec_company != "All":
                filtered_assoc = filtered_assoc[filtered_assoc['Rec_Company'] == selected_rec_company]

        if selected_rec_division != "All":
                filtered_assoc = filtered_assoc[filtered_assoc['Rec_Division'] == selected_rec_division]            
        
        # Filter by Lift threshold
        if len(filtered_assoc) > 0:
            filtered_assoc = filtered_assoc[filtered_assoc['Lift'] >= lift_threshold].copy()
        
        if len(filtered_assoc) > 0:
            if ant_col not in filtered_assoc.columns or con_col not in filtered_assoc.columns:
                for level_name, (ant, con) in level_mapping.items():
                    if ant in filtered_assoc.columns and con in filtered_assoc.columns:
                        ant_col, con_col = ant, con
                        break
                else:
                    st.warning(f"Selected category level not available. Available columns: {filtered_assoc.columns.tolist()}")
                    ant_col, con_col = None, None
            
            if ant_col and con_col:
                # Aggregate by category pairs
                agg_data = filtered_assoc.groupby([ant_col, con_col]).agg({
                    'Lift': 'mean',
                    'Confidence': 'mean',
                    'Bundle_Score': 'mean',
                    'Support': 'sum' if 'Support' in filtered_assoc.columns else 'count'
                }).reset_index()
                
                # Limit data size to prevent memory errors
                if len(agg_data) > 1000:
                    agg_data = agg_data.nlargest(1000, 'Bundle_Score')
                
                # Filter duplicates and similar products
                final_rows = []
                
                for _, row in agg_data.iterrows():
                    cat1 = str(row[ant_col]).strip()
                    cat2 = str(row[con_col]).strip()
                    
                    if not cat1 or not cat2 or cat1 == cat2:
                        continue
                    
                    final_rows.append(row)

                agg_data = pd.DataFrame(final_rows).reset_index(drop=True)
                
                # Title row
                title_col1, title_col2 = st.columns([1, 1])
                
                with title_col1:
                    st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem;'>🎯 Association Map: Bundle Score</h3>", unsafe_allow_html=True)
                
                with title_col2:
                    st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem;'>✨AI Summary✨</h3>", unsafe_allow_html=True)
                
                # 2 column layout
                left_col, right_col = st.columns([1, 1])
                
                # Bubble Chart generation
                with left_col:
                    if len(agg_data) > 0:
                        # Use full data
                        agg_data_limited = agg_data.copy()
                        
                        # Create bundle label
                        agg_data_limited['Bundle'] = agg_data_limited[ant_col].str.upper() + ' → ' + agg_data_limited[con_col].str.upper()
                        
                        # Calculate y-axis range
                        lift_min = agg_data_limited['Lift'].min()
                        lift_max = agg_data_limited['Lift'].max()
                        lift_range = lift_max - lift_min
                        
                        y_min = max(0, lift_min - lift_range * 0.1)
                        y_max = lift_max + lift_range * 0.1
                        
                        # Create bubble chart
                        fig_bubble = px.scatter(
                            agg_data_limited,
                            x='Confidence',
                            y='Lift',
                            size='Support',
                            color='Bundle_Score',
                            hover_name='Bundle',
                            hover_data={
                                'Confidence': False,
                                'Lift': False,
                                'Support': False,
                                'Bundle_Score': False
                            },
                            color_continuous_scale='RdYlGn',
                            size_max=60,
                            labels={
                                'Confidence': 'Confidence',
                                'Lift': 'Lift',
                                'Support': 'Support',
                                'Bundle_Score': 'Bundle Score'
                            }
                        )
                        
                        customdata = agg_data_limited[['Bundle', 'Lift', 'Confidence', 'Support', 'Bundle_Score']].values
                        
                        fig_bubble.update_traces(
                            customdata=customdata,
                            hovertemplate=(
                                '<b>%{customdata[0]}</b><br><br>' +
                                'Lift = %{customdata[1]:.2f}<br>' +
                                'Confidence = %{customdata[2]:.1%}<br>' +
                                'Support = %{customdata[3]:.4f}<br>' +
                                'Bundle Score = %{customdata[4]:.3f}' +
                                '<extra></extra>'
                            ),
                            marker=dict(opacity=0.8, line=dict(width=1, color='white'))
                        )
                        
                        fig_bubble.update_layout(
                            height=500,
                            margin=dict(l=80, r=40, t=40, b=60),
                            xaxis_title="Confidence",
                            yaxis_title="Lift",
                            coloraxis_colorbar=dict(
                                title="Bundle<br>Score",
                                tickfont=dict(size=13, family="Arial")
                            ),
                            hovermode='closest',
                            plot_bgcolor='white',
                            paper_bgcolor='white',
                            font=dict(size=15, family="Arial"),
                            hoverlabel=dict(bgcolor="white", font_size=16, font_family="Arial"),
                            xaxis=dict(
                                title=dict(font=dict(size=20, color="#2C3E50", weight="bold", family="Arial")),
                                tickfont=dict(size=15, color="#808080", family="Arial"),
                                tickformat='.0%',
                                showline=True,
                                linewidth=2,
                                linecolor='#808080',
                                showticklabels=False,
                                zeroline=False,
                                showgrid=False
                            ),
                            yaxis=dict(
                                title=dict(font=dict(size=20, color="#2C3E50", weight="bold", family="Arial")),
                                tickfont=dict(size=15, color="#808080", family="Arial"),
                                showline=True,
                                linewidth=2,
                                linecolor='#808080',
                                showticklabels=False,
                                zeroline=False,
                                showgrid=False,
                                range=[y_min, y_max]
                            )
                        )
                        
                        st.plotly_chart(fig_bubble, use_container_width=True, key="bubble_chart")
                        
                        st.markdown(f"**Products Shown: {len(agg_data_limited)}**")
                        
                    else:
                        st.info("No data after filtering")

                # ========== AI category summary (COMPLETE TRACING) ==========
                with right_col:
                    st.write("# 🔬 Complete Debug Trace")
                    st.write("---")
                    
                    # STEP 1: Check prerequisites
                    st.write("### STEP 1: Prerequisites")
                    if not show_all_ai:
                        st.error("❌ show_all_ai is False")
                        st.stop()
                    if not client:
                        st.error("❌ client is None")
                        st.stop()
                    if 'vectorstore' not in st.session_state:
                        st.error("❌ vectorstore not in session_state")
                        st.stop()
                    if 'agg_data' not in locals() or len(agg_data) == 0:
                        st.error("❌ agg_data is empty")
                        st.stop()
                    
                    st.success("✅ All prerequisites passed")
                    
                    # STEP 2: Extract category
                    st.write("### STEP 2: Extract Category")
                    try:
                        raw_category = agg_data.nlargest(1, 'Bundle_Score').iloc[0][ant_col]
                        cleaned_category = str(raw_category).strip()
                        st.write(f"**Extracted:** `{repr(cleaned_category)}`")
                    except Exception as e:
                        st.error(f"❌ Failed to extract: {str(e)}")
                        st.stop()
                    
                    # STEP 3: Import check
                    st.write("### STEP 3: Function Import Check")
                    st.write(f"**Function exists:** `{generate_rag_category_insights is not None}`")
                    st.write(f"**Function type:** `{type(generate_rag_category_insights)}`")
                    
                    # STEP 4: Call function with FULL TRACING
                    st.write("### STEP 4: Calling RAG Function")
                    st.write("**⏳ About to call generate_rag_category_insights...**")
                    
                    try:
                        import time
                        start = time.time()
                        
                        st.write("**Parameters:**")
                        params = {
                            'assistant_id': None,
                            'client': client,
                            'base_category': cleaned_category,
                            'target_value': selected_store if selected_store != "All" else selected_region,
                            'analysis_target': "Country" if selected_store != "All" else "Region" if selected_region != "All" else "Global",
                            'selected_company': selected_base_company,
                            'selected_division': selected_base_division,
                            'language': "English"
                        }
                        
                        st.json({
                            'base_category': params['base_category'],
                            'target_value': params['target_value'],
                            'analysis_target': params['analysis_target']
                        })
                        
                        st.write("**🚀 CALLING NOW...**")
                        
                        # THE ACTUAL CALL
                        result = generate_rag_category_insights(**params)
                        
                        elapsed = time.time() - start
                        
                        st.write(f"**⏱️ Function returned in {elapsed:.1f}s**")
                        st.write(f"**Result type:** `{type(result)}`")
                        st.write(f"**Result length:** `{len(result) if result else 0}` chars")
                        
                        if result:
                            st.write(f"**First 200 chars:**")
                            st.code(result[:200])
                            
                            st.success("✅ Got valid response!")
                            
                            # Format and display
                            formatted = format_ai_insights_html(result)
                            st.markdown(f"""
                            <div class="ai-summary">
                                <h3>AI Strategic Insights</h3>
                                {formatted}
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.error("❌ Function returned empty/None")
                            st.code(f"Result: {repr(result)}")
                        
                    except Exception as e:
                        st.error(f"❌ Exception during call: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())
        else:
            st.info(f"No association rules found with Lift ≥ {lift_threshold}")
    else:
        st.warning("Association rules file not found")
            
except Exception as e:
    st.error(f"Error: {str(e)}")
    import traceback
    with st.expander("🔍 Full Error Details"):
        st.code(traceback.format_exc())

st.markdown("---")

# -----------------------------------------------------------------------------
# Section 10: Base Product Analysis
# -----------------------------------------------------------------------------
# Purpose: Analyze and select base products using bubble chart visualization
# Modification Guide:
#   - Change chart colors: Modify color_continuous_scale parameter
#   - Adjust bubble sizes: Modify size_max parameter
#   - Customize filters: Modify filter UI components
# -----------------------------------------------------------------------------

st.markdown("<h2 style='font-size: 2.8rem; font-weight: bold; color: #1e3a8a; margin-bottom: 1.5rem; font-family: Arial, sans-serif;'>2. Base Product Analysis</h2>", unsafe_allow_html=True)

# Filters in left 50%
left_cat_col, right_empty_col = st.columns([1, 1])

with left_cat_col:
    # Title row
    title_col1, title_col2 = st.columns([1, 1])
    
    with title_col1:
        st.markdown("<p style='font-size: 1.5rem; font-weight: 600; margin-bottom: 0.5rem; font-family: Arial, sans-serif;'>📌 Associated Category</p>", unsafe_allow_html=True)
    
    with title_col2:
        st.markdown("<p style='font-size: 1.5rem; font-weight: 600; margin-bottom: 0.5rem; font-family: Arial, sans-serif;'>📌 Marginal Profit % (exclude red range)</p>", unsafe_allow_html=True)
    
    # Input row
    inner_col1, inner_col2 = st.columns([1, 1])
    
    # Left: Category selection
    with inner_col1:
        if 'category_level' in st.session_state:
            category_level = st.session_state.category_level
        else:
            category_level = "Product LV4"
        
        level_mapping = {
            "Product LV4": ('Base_Lv4', 'Rec_Lv4'),
            "Product LV3": ('Base_Lv3', 'Rec_Lv3'),
            "Product LV2": ('Base_Lv2', 'Rec_Lv2'),
            "Product LV1": ('Base_Lv1', 'Rec_Lv1')
        }
        
        ant_col, con_col = level_mapping.get(category_level, ('Base_Lv4', 'Rec_Lv4'))
        
        if ant_col in df_filtered.columns and con_col in df_filtered.columns:
            # Get unique category pairs with Bundle_Score
            category_pairs = df_filtered.groupby(ant_col).agg({
                con_col: lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0],  # Most common consequent
                'Bundle_Score': 'mean'
            }).reset_index()
            
            category_pairs = category_pairs.sort_values('Bundle_Score', ascending=False)
            
            # Create display format: "Category → Category (Bundle Score: X.XX)"
            category_display_options = []
            category_value_map = {}
            
            for _, row in category_pairs.iterrows():
                base_cat = str(row[ant_col]).strip()
                rec_cat = str(row[con_col]).strip()
                bundle_score = float(row['Bundle_Score'])
                
                display_text = f"{base_cat} → {rec_cat} (Bundle Score: {bundle_score:.2f})"
                category_display_options.append(display_text)
                category_value_map[display_text] = base_cat
            
            if len(category_display_options) > 0:
                selected_display = st.selectbox(
                    "Category",
                    options=category_display_options,
                    index=0,
                    key='base_category_selector',
                    label_visibility="collapsed"
                )
                
                # Extract actual category value
                selected_base_category = category_value_map[selected_display]
                st.session_state.selected_antecedent_category = selected_base_category
            else:
                st.warning("No categories found")
        else:
            st.warning(f"Required columns not found")
    
    # Right: MP threshold
    with inner_col2:
        if 'mp_threshold' not in st.session_state:
            st.session_state.mp_threshold = 0.0
        
        mp_threshold = st.slider(
            "MP Filter",
            min_value=0.0,
            max_value=100.0,
            value=st.session_state.mp_threshold,
            step=0.5,
            label_visibility="collapsed",
            key="mp_threshold_slider"
        )
        
        st.session_state.mp_threshold = mp_threshold

# Chart and AI summary title row
title_col1, title_col2 = st.columns([1, 1])

with title_col1:
    st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem; color: #000000; font-family: Arial, sans-serif;'>🎯 Performance Map: Sales (Size) × CVR (Color)</h3>", unsafe_allow_html=True)

with title_col2:
    st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem; font-family: Arial, sans-serif;'>✨AI Summary✨</h3>", unsafe_allow_html=True)

# Bubble chart and AI columns
bubble_analysis_col, ai_analysis_col = st.columns([1, 1])

with bubble_analysis_col:
    if 'selected_antecedent_category' in st.session_state:
        category_data = df_filtered[
            df_filtered[ant_col].str.upper() == str(st.session_state.selected_antecedent_category).upper()
        ]
        
        if len(category_data) > 0:
            bubble_data = category_data.groupby('Base_Model').first().reset_index()
            
            bubble_data['Antecedent_Model'] = bubble_data['Base_Model']
            bubble_data['Sales_Qty'] = pd.to_numeric(bubble_data['Base_Sales_Qty'], errors='coerce').fillna(0)
            bubble_data['Net_Sales'] = pd.to_numeric(bubble_data['Base_Net_Sales'], errors='coerce').fillna(0)
            bubble_data['ASP'] = bubble_data['Net_Sales'] / bubble_data['Sales_Qty'].replace(0, 1)
            bubble_data['MP_pct'] = bubble_data['Base_MP'].apply(convert_to_percent)
            bubble_data['CVR_display'] = bubble_data['Base_CVR-PDP'].apply(convert_to_percent)
            
            bubble_data_valid = bubble_data[
                (bubble_data['MP_pct'] >= mp_threshold) &
                (bubble_data['Sales_Qty'] > 0) &
                (bubble_data['ASP'] > 0)
            ].copy()
            
            if len(bubble_data_valid) > 0:
                fig_category_bubble = px.scatter(
                    bubble_data_valid,
                    x='MP_pct',
                    y='ASP',
                    size='Sales_Qty',
                    color='CVR_display',
                    hover_name='Antecedent_Model',
                    hover_data={
                        'ASP': False,
                        'Sales_Qty': False,
                        'MP_pct': False,
                        'CVR_display': False
                    },
                    color_continuous_scale='RdYlGn',
                    size_max=60,
                    labels={
                        'ASP': 'ASP ($)',
                        'Sales_Qty': 'Sales Qty',
                        'MP_pct': 'MP (%)',
                        'CVR_display': 'CVR (%)'
                    }
                )
                
                customdata = bubble_data_valid[['ASP', 'Sales_Qty', 'MP_pct', 'CVR_display']].values
                
                fig_category_bubble.update_traces(
                    customdata=customdata,
                    hovertemplate='<b>%{hovertext}</b><br><br>' +
                                  'ASP = $%{customdata[0]:,.0f}<br>' +
                                  'Sales Qty = %{customdata[1]:,.0f}<br>' +
                                  'MP = %{customdata[2]:.2f}%<br>' +
                                  'CVR = %{customdata[3]:.2f}%' +
                                  '<extra></extra>',
                    marker=dict(opacity=0.8, line=dict(width=1, color='white'))
                )
                
                fig_category_bubble.update_layout(
                    height=500,
                    margin=dict(l=80, r=40, t=40, b=60),
                    xaxis_title="Marginal Profit (%)",
                    yaxis_title="ASP ($)",
                    coloraxis_colorbar_title="CVR (%)",
                    hovermode='closest',
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font=dict(size=15, family="Arial"),
                    hoverlabel=dict(bgcolor="white", font_size=16, font_family="Arial"),
                    xaxis=dict(
                        title=dict(font=dict(size=20, color="#2C3E50", weight="bold", family="Arial")),
                        tickfont=dict(size=15, color="#808080", family="Arial"),
                        showline=True,
                        linewidth=2,
                        linecolor='#808080',
                        showticklabels=False,
                        zeroline=False
                    ),
                    yaxis=dict(
                        title=dict(font=dict(size=20, color="#2C3E50", weight="bold", family="Arial")),
                        tickfont=dict(size=15, color="#808080", family="Arial"),
                        showline=True,
                        linewidth=2,
                        linecolor='#808080',
                        showticklabels=False,
                        zeroline=False
                    ),
                    coloraxis_colorbar=dict(title="CVR (%)", tickfont=dict(size=13, family="Arial"))
                )
                
                fig_category_bubble.update_xaxes(showgrid=False)
                fig_category_bubble.update_yaxes(showgrid=False)
                
                st.plotly_chart(fig_category_bubble, use_container_width=True, key="category_products_bubble")
                
                st.markdown(f"**Products Shown: {len(bubble_data_valid)}**")
            else:
                st.info("No valid data for bubble chart")
        else:
            st.info("No products in selected category")
    else:
        st.info("Please select a category")

with ai_analysis_col:
    if show_all_ai and client and 'vectorstore' in st.session_state:
        # ⭐ FIX: selected_base_model 존재 여부 확인
        if 'selected_base_model' not in locals() or not selected_base_model:
            st.info("💡 Please select a base model first")
        else:
            # ⭐ Cache key for product insights
            cache_key = f"prod_{selected_base_model}_{selected_store}_{selected_region}_{mp_threshold}"
            
            if cache_key in st.session_state.get('ai_cache', {}):
                ai_summary = st.session_state.ai_cache[cache_key]
                st.markdown(f"""
                <div class="ai-summary" style="min-height: 400px;">
                    <h3>AI Product Insights <span style="font-size:0.8rem;color:#999;">(cached)</span></h3>
                    {format_ai_insights_html(ai_summary)}
                </div>
                """, unsafe_allow_html=True)
            else:
                with st.spinner("Analyzing with AI..."):
                    try:
                        if 'bubble_data_valid' in locals() and len(bubble_data_valid) > 0:
                            ai_summary = generate_rag_product_insights(
                                assistant_id=None,
                                client=client,
                                base_model=st.session_state.get('selected_antecedent_category', 'Unknown'),
                                target_value=selected_store if selected_store != "All" else selected_region,
                                bubble_data=bubble_data_valid,
                                selected_company=selected_base_company,
                                selected_division=selected_base_division,
                                language="English"
                            )
                            
                            if ai_summary and len(ai_summary.strip()) > 0:
                                # ⭐ Store in cache
                                if 'ai_cache' not in st.session_state:
                                    st.session_state.ai_cache = {}
                                st.session_state.ai_cache[cache_key] = ai_summary
                                
                                formatted_summary = format_ai_insights_html(ai_summary)
                                
                                st.markdown(f"""
                                <div class="ai-summary" style="min-height: 400px;">
                                    <h3>AI Product Insights</h3>
                                    {formatted_summary}
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.info("AI analysis returned no results")
                        else:
                            st.info("No data available for AI analysis")
                                
                    except Exception as e:
                        st.error(f"❌ AI Error: {str(e)}")
                        import traceback
                        with st.expander("🔍 Error Details"):
                            st.code(traceback.format_exc())
    
    elif show_all_ai and not client:
        st.info("OpenAI API key not configured")
    
    elif not show_all_ai:
        st.markdown("""
        <div class="ai-summary" style="min-height: 400px; display: flex; align-items: center; justify-content: center;">
            <p style="font-size: 1.2rem; color: #6c757d; text-align: center;">
                Enable AI analysis above to see product insights
            </p>
        </div>
        """, unsafe_allow_html=True)

# Base Model Selection
st.markdown("<p style='font-size: 1.5rem; font-weight: 600; margin-bottom: 0.5rem; font-family: Arial, sans-serif;'>📌 Base Model Selection</p>", unsafe_allow_html=True)

filter_row_col1, filter_row_col2 = st.columns([1, 1])

with filter_row_col1:
    if 'selected_antecedent_category' in st.session_state:
        category_models = df_filtered[
            df_filtered[ant_col].str.upper() == str(st.session_state.selected_antecedent_category).upper()
        ]
        
        if len(category_models) > 0:
            category_models_sorted = category_models.groupby('Base_Model').first().reset_index()
            category_models_sorted['Sales_Qty_num'] = pd.to_numeric(category_models_sorted['Base_Sales_Qty'], errors='coerce').fillna(0)
            category_models_sorted = category_models_sorted.sort_values('Sales_Qty_num', ascending=False)
            
            base_product_candidates = category_models_sorted['Base_Model'].tolist()
            
            selected_base_model = st.selectbox(
                "Base Model",
                options=base_product_candidates,
                index=0,
                label_visibility="collapsed",
                key="base_product_selector"
            )
            
            # Store base product data for later use
            base_product_row = category_models_sorted[
                category_models_sorted['Base_Model'].str.upper() == selected_base_model.upper()
            ]
            
            if len(base_product_row) > 0:
                base_product_data = base_product_row.iloc[0].to_dict()
                base_asp = float(base_product_data.get('Base_ASP', 0))
                base_margin_pct = convert_to_percent(base_product_data.get('Base_MP', 0))
                base_coi = float(base_product_data.get('Base_COI', 0))
                base_company = str(base_product_data.get('Base_Company', 'N/A'))
                base_division = str(base_product_data.get('Base_Division', 'N/A'))
                base_category = str(base_product_data.get('Base_Lv4', 'N/A'))
            else:
                base_product_data = {}
                base_asp = 0
                base_margin_pct = 0
                base_coi = 0
                base_company = 'N/A'
                base_division = 'N/A'
                base_category = 'N/A'
        else:
            st.warning("No models found")
            st.stop()
    else:
        st.warning("Please select a category")
        st.stop()

# Display selected base product card
st.markdown("<br>", unsafe_allow_html=True)

if 'selected_base_model' in locals():
    base_col1, base_col2 = st.columns(2)
    
    with base_col1:
        base_image_url = get_product_image(selected_base_model, image_dict)
        
        base_mp_display = f"{base_margin_pct:.1f}%" if base_margin_pct >= 0 else f"<span style='color: red;'>△{abs(base_margin_pct):.1f}%</span>"
        base_coi_display = f"{base_coi:.1%}" if base_coi >= 0 else f"<span style='color: red;'>△{abs(base_coi):.1%}</span>"
        
        # Image HTML - only if image exists
        image_html = ""
        if base_image_url:
            image_html = f'<div style="flex: 1; display: flex; align-items: center; justify-content: center; padding: 10px;"><img src="{base_image_url}" style="max-width: 100%; max-height: 400px; object-fit: contain;"></div>'
        
        st.markdown(f"""
<div style="display: flex; gap: 10px; align-items: stretch; border: 3px solid #3498DB; border-radius: 10px; padding: 15px; background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
    <div style="flex: 2; display: flex; flex-direction: column; justify-content: space-between;">
        <div>
            <h3 style="color: #2C3E50; margin-bottom: 5px; font-size: 1.5rem;">🎯 {selected_base_model.upper()}</h3>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Company:</strong> {base_company}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Division:</strong> {base_division}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Product:</strong> {base_category.upper()}</p>
            <hr style="margin: 15px 0; border: none; border-top: 1px solid #e0e0e0;">
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>ASP:</strong> ${base_asp:,.0f}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Marginal Profit:</strong> {base_mp_display}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>COI:</strong> {base_coi_display}</p>
        </div>
    </div>
    {image_html}
</div>
""", unsafe_allow_html=True)
    
    with base_col2:
        if not trend_df.empty:
            base_trend = trend_df[trend_df['Model'].str.upper() == selected_base_model.upper()].copy()
            
            if selected_store != "All":
                base_trend = base_trend[base_trend['Store_Name'].str.upper() == selected_store.upper()]
            elif selected_region != "All":
                base_trend = base_trend[base_trend['Region'].str.upper() == selected_region.upper()]
            
            if len(base_trend) > 0:
                for col in ['Order_Qty', 'Sales Qty', 'PDP', 'Marginal Profit', 'Net Sales']:
                    if col in base_trend.columns:
                        base_trend[col] = base_trend[col].astype(str).str.replace(',', '').astype(float)
                
                agg_dict = {}
                for col in ['Order_Qty', 'Sales Qty', 'PDP', 'Marginal Profit', 'Net Sales']:
                    if col in base_trend.columns:
                        agg_dict[col] = 'sum'
                
                if agg_dict:
                    base_trend = base_trend.groupby('YYYYMM', as_index=False).agg(agg_dict)
                
                fig_base = create_trend_chart(base_trend, selected_base_model)
                if fig_base:
                    st.plotly_chart(fig_base, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# Get association data for selected base model
base_assoc_data = df_filtered[
    df_filtered['Base_Model'].str.upper() == selected_base_model.upper()
].copy()

# -----------------------------------------------------------------------------
# Section 11: Recommended Product Analysis
# -----------------------------------------------------------------------------
# Purpose: Display and analyze recommended products with discount calculations
# Modification Guide:
#   - Change discount calculation: Modify expected_add_discount formula
#   - Adjust chart parameters: Modify px.scatter settings
#   - Customize AI insights: Modify generate_rag_bundle_insights parameters
# -----------------------------------------------------------------------------

st.markdown("<h2 style='font-size: 3.0rem; font-weight: bold; color: #1e3a8a; margin-bottom: 1.5rem; '>3. Recommended Product Analysis</h2>", unsafe_allow_html=True)

# ⭐ Get association data for selected base model
base_assoc_data = df_filtered[
    df_filtered['Base_Model'].str.upper() == selected_base_model.upper()
].copy()

# Filter recommendations with discount available only
rec_filtered = base_assoc_data[
    pd.to_numeric(base_assoc_data.get('Optimal_Discount', 0), errors='coerce').fillna(0) > 0
].copy()

if len(rec_filtered) > 0:
    # Remove duplicates and sort by Bundle_Score
    recommended_candidates = rec_filtered.groupby('Rec_Model').first().reset_index()
    
    # Check Bundle_Score column and convert to numeric
    if 'Bundle_Score' in recommended_candidates.columns:
        recommended_candidates['Bundle_Score_num'] = pd.to_numeric(
            recommended_candidates['Bundle_Score'], 
            errors='coerce'
        ).fillna(0)
    else:
        recommended_candidates['Bundle_Score_num'] = (
            pd.to_numeric(recommended_candidates['Lift'], errors='coerce').fillna(0) * 
            pd.to_numeric(recommended_candidates['Confidence'], errors='coerce').fillna(0)
        )
    
    # Sort by Bundle_Score in descending order
    recommended_candidates = recommended_candidates.sort_values('Bundle_Score_num', ascending=False)
    
    # Prepare data
    recommended_candidates['Consequent_Model'] = recommended_candidates['Rec_Model']
    recommended_candidates['Consequent_Category'] = recommended_candidates['Rec_Lv4']
    recommended_candidates['Order_Qty'] = pd.to_numeric(recommended_candidates['Rec_Order_Qty'], errors='coerce').fillna(0)
    recommended_candidates['Sales_Qty'] = pd.to_numeric(recommended_candidates['Rec_Sales_Qty'], errors='coerce').fillna(0)
    recommended_candidates['Net_Sales'] = pd.to_numeric(recommended_candidates['Rec_Net_Sales'], errors='coerce').fillna(0)
    recommended_candidates['Marginal_Profit'] = pd.to_numeric(recommended_candidates['Rec_Marginal_Profit'], errors='coerce').fillna(0)
    recommended_candidates['confidence'] = recommended_candidates['Confidence']
    
    # Use columns from CSV as-is
    recommended_candidates['ASP'] = recommended_candidates['Rec_ASP']
    recommended_candidates['MP_pct'] = recommended_candidates['Rec_MP'].apply(convert_to_percent)
    recommended_candidates['CVR_display'] = recommended_candidates['Rec_CVR-PDP'].apply(convert_to_percent)
    
    # Calculate Qty_for_calc
    recommended_candidates['Qty_for_calc'] = recommended_candidates.apply(
        lambda row: row['Order_Qty'] if row['Order_Qty'] > 0 else row['Sales_Qty'], 
        axis=1
    )
    
    # Filter valid data only
    bubble_data_valid = recommended_candidates[
        (recommended_candidates['Qty_for_calc'] > 0) &
        (recommended_candidates['ASP'] > 0)
    ].copy()
    
    if len(bubble_data_valid) > 0:
        # Title
        title_col1, title_col2 = st.columns([1, 1])
        
        with title_col1:
            st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem; color: #000000;'>🎯 Performance Map: Sales (Size) × CVR (Color)</h3>", unsafe_allow_html=True)
        
        with title_col2:
            st.markdown("<h3 style='font-size: 1.8rem; font-weight: 600; margin-bottom: 0.5rem;'>✨AI Summary✨</h3>", unsafe_allow_html=True)
        
        # Bubble chart + AI
        bubble_col, ai_col = st.columns([1, 1])
        
        with bubble_col:
            # Sort by Sales Qty (Qty_for_calc) in descending order
            bubble_data_valid_sorted = bubble_data_valid.sort_values('Qty_for_calc', ascending=False).reset_index(drop=True)
            
            fig_bubble = px.scatter(
                bubble_data_valid_sorted,
                x='MP_pct',
                y='ASP',
                size='Qty_for_calc',
                color='CVR_display',
                hover_name='Consequent_Model',
                hover_data={
                    'ASP': False,
                    'Qty_for_calc': False,
                    'MP_pct': False,
                    'CVR_display': False
                },
                color_continuous_scale='RdYlGn',
                size_max=60,
                labels={
                    'MP_pct': 'MP (%)',
                    'ASP': 'ASP ($)',
                    'CVR_display': 'CVR (%)',
                    'Qty_for_calc': 'Sales Qty'
                }
            )
            
            customdata = bubble_data_valid_sorted[['ASP', 'Qty_for_calc', 'MP_pct', 'CVR_display']].values
            
            fig_bubble.update_traces(
                customdata=customdata,
                hovertemplate='<b>%{hovertext}</b><br><br>' +
                              'ASP = $%{customdata[0]:,.0f}<br>' +
                              'Sales Qty = %{customdata[1]:,.0f}<br>' +
                              'MP = %{customdata[2]:.1f}%<br>' +
                              'CVR = %{customdata[3]:.2f}%' +
                              '<extra></extra>',
                marker=dict(opacity=0.8, line=dict(width=1, color='white'))
            )
            
            fig_bubble.update_layout(
                height=500,
                margin=dict(l=80, r=40, t=40, b=60),
                xaxis_title="Marginal Profit (%)",
                yaxis_title="ASP ($)",
                coloraxis_colorbar_title="CVR (%)",
                hovermode='closest',
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(size=15),
                hoverlabel=dict(bgcolor="white", font_size=16, font_family="Arial"),
                xaxis=dict(
                    title=dict(font=dict(size=20, color="#2C3E50", weight="bold")),
                    tickfont=dict(size=15, color="#808080"),
                    showline=True,
                    linewidth=2,
                    linecolor='#808080',
                    showticklabels=False,
                    zeroline=False
                ),
                yaxis=dict(
                    title=dict(font=dict(size=20, color="#2C3E50", weight="bold")),
                    tickfont=dict(size=15, color="#808080"),
                    showline=True,
                    linewidth=2,
                    linecolor='#808080',
                    showticklabels=False,
                    zeroline=False
                ),
                coloraxis_colorbar=dict(title="CVR (%)", tickfont=dict(size=13))
            )
            
            fig_bubble.update_xaxes(showgrid=False)
            fig_bubble.update_yaxes(showgrid=False)
            
            st.plotly_chart(fig_bubble, use_container_width=True, key="recommendation_bubble")
        
        # AI bundle summary (OPTIMIZED)
        with ai_col:
            if show_all_ai and client and 'vectorstore' in st.session_state:
                # Cache key for bundle insights
                cache_key = f"bundle_{selected_base_model}_{bubble_data_valid_sorted.iloc[0]['Consequent_Model']}_{selected_store}_{selected_region}"
                
                if cache_key in st.session_state.get('ai_cache', {}):
                    ai_summary = st.session_state.ai_cache[cache_key]
                    st.markdown(f"""
                    <div class="ai-summary" style="min-height: 400px;">
                        <h3>AI Bundle Insights <span style="font-size:0.8rem;color:#999;">(cached)</span></h3>
                        {format_ai_insights_html(ai_summary)}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    with st.spinner("Analyzing with AI..."):
                        try:
                            if 'bubble_data_valid_sorted' in locals() and len(bubble_data_valid_sorted) > 0:
                                top_rec = bubble_data_valid_sorted.iloc[0]
                                rec_model = top_rec['Consequent_Model']
                                
                                ai_summary = generate_rag_bundle_insights(
                                    assistant_id=None,
                                    client=client,
                                    base_model=selected_base_model,
                                    rec_model=rec_model,
                                    target_value=selected_store if selected_store != "All" else selected_region,
                                    selected_company=selected_base_company,
                                    selected_division=selected_base_division,
                                    language="English"
                                )
                                
                                if ai_summary and len(ai_summary.strip()) > 0:
                                    # Store in cache
                                    if 'ai_cache' not in st.session_state:
                                        st.session_state.ai_cache = {}
                                    st.session_state.ai_cache[cache_key] = ai_summary
                                    
                                    formatted_summary = format_ai_insights_html(ai_summary)
                                    
                                    st.markdown(f"""
                                    <div class="ai-summary" style="min-height: 400px;">
                                        <h3>AI Bundle Insights</h3>
                                        {formatted_summary}
                                    </div>
                                    """, unsafe_allow_html=True)
                                else:
                                    st.info("AI analysis returned no results")
                            else:
                                st.info("No data available for AI analysis")
                                
                        except Exception as e:
                            st.error(f"❌ AI Error: {str(e)}")
                            import traceback
                            with st.expander("🔍 Error Details"):
                                st.code(traceback.format_exc())
            
            elif show_all_ai and not client:
                st.info("OpenAI API key not configured")
            
            elif not show_all_ai:
                st.markdown("""
                <div class="ai-summary" style="min-height: 400px; display: flex; align-items: center; justify-content: center;">
                    <p style="font-size: 1.2rem; color: #6c757d; text-align: center;">
                        Enable AI analysis above to see bundle insights
                    </p>
                </div>
                """, unsafe_allow_html=True)
else:
    st.info("No recommendations with discount available for this product")
    recommended_candidates = pd.DataFrame()  # ⭐ 빈 DataFrame 생성

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Section 12: Recommended Model Selection (Simplified)
# -----------------------------------------------------------------------------
# Purpose: Multi-select UI for recommended products
# Modification Guide:
#   - Change default selection count: Modify [:3] slice
#   - Adjust layout: Modify columns ratio
#   - Add sorting options: Modify sort_values parameters
# -----------------------------------------------------------------------------

# ⭐ FIX: recommended_candidates 존재 여부 확인
if 'recommended_candidates' in locals() and len(recommended_candidates) > 0:
    # Sort by Sales Qty in descending order
    bubble_data_valid_sorted = recommended_candidates.sort_values('Qty_for_calc', ascending=False).reset_index(drop=True)
    all_products = bubble_data_valid_sorted['Consequent_Model'].tolist()
    
    if 'last_base_model_for_selection' not in st.session_state:
        st.session_state.last_base_model_for_selection = selected_base_model
        st.session_state.selected_products_from_chart = all_products[:3]
    elif st.session_state.last_base_model_for_selection != selected_base_model:
        st.session_state.last_base_model_for_selection = selected_base_model
        st.session_state.selected_products_from_chart = all_products[:3]
    
    def toggle_product_selection(model_name):
        if model_name in st.session_state.selected_products_from_chart:
            st.session_state.selected_products_from_chart.remove(model_name)
        else:
            st.session_state.selected_products_from_chart.append(model_name)
    
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.markdown("<p style='font-size: 1.5rem; font-weight: 600; font-family: Arial, sans-serif;'>📌 Recommended Model Selection</p>", unsafe_allow_html=True)
        
        # Display checkboxes in horizontal grid (6 per row)
        num_products = min(len(all_products), 24)  # Show up to 24 products
        num_rows = (num_products + 5) // 6  # Calculate number of rows needed (6 per row)
        
        for row_idx in range(num_rows):
            cols = st.columns(6)
            for col_idx in range(6):
                product_idx = row_idx * 6 + col_idx
                if product_idx < num_products:
                    model = all_products[product_idx]
                    is_selected = model in st.session_state.selected_products_from_chart
                    with cols[col_idx]:
                        st.checkbox(
                            f"{model.upper()}",
                            value=is_selected,
                            key=f"sel_{selected_base_model}_{product_idx}_final",
                            on_change=toggle_product_selection,
                            args=(model,),
                            label_visibility="visible"
                        )
        
        st.markdown("")
        
        # Buttons side by side
        btn_col1, btn_col2 = st.columns([1, 1])
        
        with btn_col1:
            if st.button("Top 3", key=f"top3_{selected_base_model}_final", use_container_width=True):
                st.session_state.selected_products_from_chart = all_products[:3]
                st.rerun()
        
        with btn_col2:
            if st.button("Clear", key=f"clear_{selected_base_model}_final", use_container_width=True):
                st.session_state.selected_products_from_chart = []
                st.rerun()
        
        st.markdown(f"**Selected: {len(st.session_state.selected_products_from_chart)}**")
else:
    # ⭐ No recommendations available
    st.info("No recommendations available. Please select a different base product or adjust filters.")

# -----------------------------------------------------------------------------
# Section 13: Selected Bundle Products with Dynamic Calculation
# -----------------------------------------------------------------------------
# Purpose: Display selected bundle products with metrics and trend charts
# Modification Guide:
#   - Change card layout: Modify columns ratio
#   - Adjust metric display: Modify HTML template in st.markdown
#   - Customize trend chart: Modify create_trend_chart call
# -----------------------------------------------------------------------------

# ⭐ FIX: recommended_candidates 존재 여부 확인
if 'recommended_candidates' in locals() and len(recommended_candidates) > 0 and 'selected_products_from_chart' in st.session_state:
    # Apply filter
    filtered_candidates = recommended_candidates.copy()
    
    if 'discount_filter' in locals() and discount_filter in ["Discount Available", "Widget Only"]:
        if discount_filter == "Discount Available":
            filtered_candidates = filtered_candidates[
                filtered_candidates['Optimal_Discount_num'] > 0
            ]
        elif discount_filter == "Widget Only":
            filtered_candidates = filtered_candidates[
                (pd.isna(filtered_candidates.get('Optimal_Discount'))) | 
                (filtered_candidates['Optimal_Discount_num'] == 0)
            ]
    
    selected_from_bubble = [
        m for m in st.session_state.selected_products_from_chart 
        if m in filtered_candidates['Consequent_Model'].tolist()
    ]
    
    if len(selected_from_bubble) > 0:
        for idx, rec_model in enumerate(selected_from_bubble):
            rec_data = filtered_candidates[
                filtered_candidates['Consequent_Model'].str.upper() == rec_model.upper()
            ]
            
            if len(rec_data) == 0:
                continue
            
            rec_row = rec_data.iloc[0]
            
            rec_asp = float(rec_row.get('Rec_ASP', 0))
            rec_mp = float(rec_row.get('Rec_MP', 0))
            rec_coi = float(rec_row.get('Rec_COI', 0))
            
            rec_company = str(rec_row.get('Rec_Company', 'N/A'))
            rec_division = str(rec_row.get('Rec_Division', 'N/A'))
            rec_category = str(rec_row.get('Rec_Lv4', 'N/A'))
            
            optimal_discount = float(rec_row.get('Optimal_Discount', 0)) if pd.notna(rec_row.get('Optimal_Discount')) else None
            add_sales_pct = float(rec_row.get('Add_Sales_pct', 0))
            exp_mp_pct = float(rec_row.get('Exp_MP_pct', 0))
            exp_coi_pct = float(rec_row.get('Exp_COI_pct', 0))
            
            show_discount_metrics = optimal_discount is not None and optimal_discount > 0
            
            rec_col1, rec_col2 = st.columns(2)
            
            with rec_col1:
                rec_image_url = get_product_image(rec_model, image_dict)
                
                rec_mp_display = f"{rec_mp:.1%}" if rec_mp >= 0 else f"<span style='color: red;'>△{abs(rec_mp):.1%}</span>"
                rec_coi_display = f"{rec_coi:.1%}" if rec_coi >= 0 else f"<span style='color: red;'>△{abs(rec_coi):.1%}</span>"
                
                if show_discount_metrics:
                    optimal_discount_display = f"{optimal_discount:.1%}" if optimal_discount >= 0 else f"<span style='color: red;'>△{abs(optimal_discount):.1%}</span>"
                    add_sales_pct_display = f"{add_sales_pct:.1%}"
                    
                    # Calculate absolute values and changes
                    expected_mp_absolute = rec_mp * (1 + exp_mp_pct)
                    expected_coi_absolute = rec_coi * (1 + exp_coi_pct)
                    
                    mp_change_pp = (expected_mp_absolute - rec_mp) * 100  # percentage point
                    coi_change_pp = (expected_coi_absolute - rec_coi) * 100  # percentage point
                    
                    # Format with arrows and colors
                    if mp_change_pp > 0:
                        mp_change_display = f"{expected_mp_absolute:.1%} (<span style='color: #2E7D32; font-weight: bold;'>{mp_change_pp:.1f}%p↑</span>)"
                    elif mp_change_pp < 0:
                        mp_change_display = f"{expected_mp_absolute:.1%} (<span style='color: #C62828; font-weight: bold;'>{abs(mp_change_pp):.1f}%p↓</span>)"
                    else:
                        mp_change_display = f"{expected_mp_absolute:.1%} (0.0%p)"
                    
                    if coi_change_pp > 0:
                        coi_change_display = f"{expected_coi_absolute:.1%} (<span style='color: #2E7D32; font-weight: bold;'>{coi_change_pp:.1f}%p↑</span>)"
                    elif coi_change_pp < 0:
                        coi_change_display = f"{expected_coi_absolute:.1%} (<span style='color: #C62828; font-weight: bold;'>{abs(coi_change_pp):.1f}%p↓</span>)"
                    else:
                        coi_change_display = f"{expected_coi_absolute:.1%} (0.0%p)"
                    
                    if optimal_discount < 0:
                        discount_bg_color = "#FFEBEE"
                        discount_text_color = "#C62828"
                    else:
                        discount_bg_color = "#E8F5E9"
                        discount_text_color = "#2E7D32"
                    
                    extra_metrics = f"""<hr style="margin: 15px 0; border: none; border-top: 2px solid #E74C3C;">
<p style="background: {discount_bg_color}; color: {discount_text_color}; padding: 8px; border-radius: 5px; margin: 5px 0; font-size: 1.2rem;"><strong>1️⃣ Optimal Discount:</strong> {optimal_discount_display}</p>
<p style="background: #FEF5E7; padding: 8px; border-radius: 5px; margin: 5px 0; font-size: 1.2rem;"><strong>2️⃣ Exp.Additional Sales:</strong> {add_sales_pct_display}</p>
<p style="background: #EBF5FB; padding: 8px; border-radius: 5px; margin: 5px 0; font-size: 1.2rem;"><strong>3️⃣ Expected MP:</strong> {mp_change_display}</p>
<p style="background: #F3E5F5; padding: 8px; border-radius: 5px; margin: 5px 0; font-size: 1.2rem;"><strong>4️⃣ Expected COI:</strong> {coi_change_display}</p>"""
                else:
                    extra_metrics = ""
                
                # Image HTML - only if image exists
                image_html = ""
                if rec_image_url:
                    image_html = f'<div style="flex: 1; display: flex; align-items: center; justify-content: center; padding: 10px;"><img src="{rec_image_url}" style="max-width: 100%; max-height: 400px; object-fit: contain;"></div>'
                
                st.markdown(f"""
<div style="display: flex; gap: 10px; align-items: stretch; border: 3px solid #E74C3C; border-radius: 10px; padding: 15px; background: white; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
    <div style="flex: 2; display: flex; flex-direction: column; justify-content: space-between;">
        <div>
            <h3 style="color: #C0392B; margin-bottom: 5px; font-size: 1.5rem;">#{idx + 1} {rec_model.upper()}</h3>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Company:</strong> {rec_company}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Division:</strong> {rec_division}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Product:</strong> {rec_category.upper()}</p>
            <hr style="margin: 15px 0; border: none; border-top: 1px solid #e0e0e0;">
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>ASP:</strong> ${rec_asp:,.0f}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>Marginal Profit:</strong> {rec_mp_display}</p>
            <p style="font-size: 1.2rem; margin: 4px 0;"><strong>COI:</strong> {rec_coi_display}</p>
            {extra_metrics}
        </div>
    </div>
    {image_html}
</div>
""", unsafe_allow_html=True)
            
            with rec_col2:
                if not trend_df.empty:
                    rec_trend = trend_df[trend_df['Model'].str.upper() == rec_model.upper()].copy()
                    
                    if selected_store != "All":
                        rec_trend = rec_trend[rec_trend['Store_Name'].str.upper() == selected_store.upper()]
                    elif selected_region != "All":
                        rec_trend = rec_trend[rec_trend['Region'].str.upper() == selected_region.upper()]
                    
                    if len(rec_trend) > 0:
                        for col in ['Order_Qty', 'Sales Qty', 'PDP', 'Marginal Profit', 'Net Sales']:
                            if col in rec_trend.columns:
                                rec_trend[col] = rec_trend[col].astype(str).str.replace(',', '').astype(float)
                        
                        agg_dict = {}
                        for col in ['Order_Qty', 'Sales Qty', 'PDP', 'Marginal Profit', 'Net Sales']:
                            if col in rec_trend.columns:
                                agg_dict[col] = 'sum'
                        
                        if agg_dict:
                            rec_trend = rec_trend.groupby('YYYYMM', as_index=False).agg(agg_dict)
                        
                        fig_rec = create_trend_chart(rec_trend, rec_model)
                        if fig_rec:
                            st.plotly_chart(fig_rec, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Section 14: Web Widget Generation Functions (Scroll Fixed)
# -----------------------------------------------------------------------------
# Purpose: Generate bundle widget HTML for PDP and ATC pages (fixed position while scrolling)
# Modification Guide:
#   - Widget position: Change position: fixed coordinates (bottom, right)
#   - z-index: Adjust to display above other elements
#   - Responsive design: Add media queries for mobile/tablet
# -----------------------------------------------------------------------------

def generate_pdp_widget_html():
    """
    Generate bundle widget HTML for PDP page (local Cart page integration)
    """
    
    if 'selected_products_from_chart' not in st.session_state or len(st.session_state.selected_products_from_chart) == 0:
        bundle_data = []
        category_confidence = 0
    else:
        bundle_data = []
        category_confidence = 0
        
        # Get category-level confidence (same for all products in same category)
        first_row = df_filtered[
            (df_filtered['Base_Model'].str.upper() == selected_base_model.upper()) &
            (df_filtered['Rec_Model'].str.upper() == st.session_state.selected_products_from_chart[0].upper())
        ]
        
        if len(first_row) > 0:
            confidence = float(first_row.iloc[0].get('Confidence', 0))
            # Convert to percentage
            if confidence <= 1:
                category_confidence = round(confidence * 100, 1)
            else:
                category_confidence = round(confidence, 1)
            
            print(f"DEBUG - Category Confidence: {confidence} → {category_confidence}%")
        
        for model_code in st.session_state.selected_products_from_chart:
            try:
                # Find product info from Association_master.csv
                assoc_row = df_filtered[
                    (df_filtered['Base_Model'].str.upper() == selected_base_model.upper()) &
                    (df_filtered['Rec_Model'].str.upper() == model_code.upper())
                ]
                
                if len(assoc_row) == 0:
                    continue
                
                row = assoc_row.iloc[0]
                
                # Calculate price
                order_qty = float(row.get('Rec_Order_Qty', 0))
                if order_qty == 0:
                    order_qty = float(row.get('Rec_Sales_Qty', 0))
                
                net_sales = float(row.get('Rec_Net_Sales', 0))
                original_price = net_sales / order_qty if order_qty > 0 else 0
                
                # Get discount from CSV
                optimal_discount = float(row.get('Optimal_Discount', 0)) if pd.notna(row.get('Optimal_Discount')) else 0
                
                # Convert to percentage (if in 0-1 range)
                if optimal_discount < 1 and optimal_discount > 0:
                    discount_percent = optimal_discount * 100
                else:
                    discount_percent = optimal_discount
                
                # Ensure non-negative discount
                discount_percent = max(0, discount_percent)
                
                # Category
                category = str(row.get('Rec_Lv4', 'N/A')).upper()
                
                # Image
                image_url = get_product_image(model_code, image_dict)
                if not image_url:
                    image_url = f'https://via.placeholder.com/80x80?text={model_code[:10]}'
                
                bundle_data.append({
                    'id': model_code,
                    'name': str(model_code).upper(),
                    'category': category,
                    'imageUrl': image_url,
                    'originalPrice': round(original_price, 2),
                    'discountPercent': round(discount_percent, 2),
                    'isSelected': True
                })
                
            except Exception as e:
                print(f"Error processing {model_code}: {str(e)}")
                continue
    
    bundle_json = json.dumps(bundle_data, indent=4, ensure_ascii=False)
    
    base_product_json = json.dumps({
        'id': selected_base_model,
        'name': selected_base_model.upper(),
        'price': round(base_asp, 2)
    }, indent=4)
    
    # PDP widget HTML
    widget_html = f'''
<!-- LG Bundle Widget - PDP (Local Cart Integration) -->
<style>
/* Widget container */
.lg-bundle-widget {{
    position: fixed !important;
    bottom: 20px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: white;
    border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    z-index: 9999999999 !important;
    overflow: hidden;
    transition: all 0.3s ease;
    font-family: 'LG Smart UI', Arial, sans-serif;
}}

.lg-bundle-widget.minimized {{
    width: 60px;
    height: 60px;
}}

.lg-widget-header {{
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    cursor: pointer;
    user-select: none;
}}

.lg-widget-title {{
    font-size: 18px;
    font-weight: bold;
}}

.lg-widget-toggle {{
    background: none;
    border: none;
    color: white;
    font-size: 24px;
    cursor: pointer;
    padding: 0;
    width: 30px;
    height: 30px;
}}

.lg-widget-content {{
    max-height: 450px;
    overflow-y: auto;
    padding: 16px;
    background: #fafafa;
}}

.lg-widget-info {{
    padding: 12px 16px;
    background: #f0f0f0;
    border-bottom: 1px solid #e0e0e0;
    text-align: center;
    font-size: 13px;
    color: #666;
}}

.lg-widget-info strong {{
    color: #A50034;
    font-weight: 600;
}}

.lg-widget-content::-webkit-scrollbar {{
    width: 6px;
}}

.lg-widget-content::-webkit-scrollbar-thumb {{
    background: #A50034;
    border-radius: 3px;
}}

.lg-bundle-item {{
    display: flex;
    gap: 12px;
    padding: 12px;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    margin-bottom: 12px;
    cursor: pointer;
    transition: all 0.2s;
    background: white;
}}

.lg-bundle-item:hover {{
    border-color: #A50034;
    box-shadow: 0 2px 8px rgba(165,0,52,0.1);
    transform: translateY(-2px);
}}

.lg-bundle-item.selected {{
    border-color: #A50034;
    background: #FFF5F7;
}}

.lg-item-image {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
}}

.lg-item-info {{
    flex: 1;
}}

.lg-item-name {{
    font-weight: 600;
    font-size: 14px;
    margin-bottom: 4px;
    color: #333;
}}

.lg-item-category {{
    color: #666;
    font-size: 12px;
    margin-bottom: 8px;
}}

.lg-item-price {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
    flex-wrap: wrap;
}}

.lg-original-price {{
    text-decoration: line-through;
    color: #999;
    font-size: 13px;
}}

.lg-discount-price {{
    color: #A50034;
    font-weight: bold;
    font-size: 16px;
}}

.lg-discount-badge {{
    background: #A50034;
    color: white;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
}}

.lg-checkbox {{
    width: 20px;
    height: 20px;
    border: 2px solid #A50034;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    transition: all 0.2s;
}}

.lg-checkbox.checked {{
    background: #A50034;
}}

.lg-checkbox.checked::after {{
    content: '✓';
    color: white;
    font-size: 14px;
    font-weight: bold;
}}

.lg-widget-actions {{
    padding: 16px;
    border-top: 1px solid #e0e0e0;
    background: white;
}}

.lg-add-to-cart-btn {{
    width: 100%;
    background: #A50034;
    color: white;
    border: none;
    padding: 14px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

.lg-add-to-cart-btn:hover {{
    background: #8B0028;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(165,0,52,0.3);
}}

.lg-add-to-cart-btn:disabled {{
    background: #ccc;
    cursor: not-allowed;
}}

@media (max-width: 768px) {{
    .lg-bundle-widget {{
        width: 90vw !important;
        max-width: 400px;
        bottom: 10px !important;
        right: 5vw !important;
    }}
}}

.lg-bundle-widget.minimized .lg-widget-header {{
    padding: 10px;
    justify-content: center;
}}

.lg-bundle-widget.minimized .lg-widget-title {{
    display: none;
}}

.lg-bundle-widget.minimized .lg-widget-toggle {{
    font-size: 30px;
}}
</style>

<div class="lg-bundle-widget" id="lgBundleWidget">
    <div class="lg-widget-header" onclick="LGBundle.toggleWidget()">
        <div class="lg-widget-title">🎁 Bundle Offers</div>
        <button class="lg-widget-toggle" id="lgToggleBtn">−</button>
    </div>
    
    <div class="lg-widget-info">
        👥 <strong>{category_confidence}%</strong> customers buy these together
    </div>
    
    <div class="lg-widget-content" id="lgWidgetContent">
        <div id="lgBundleList"></div>
    </div>
    
    <div class="lg-widget-actions">
        <button class="lg-add-to-cart-btn" onclick="LGBundle.addToCart()">
            Add Bundle to Cart
        </button>
    </div>
</div>

<script>
const LGBundle = (function() {{
    const bundleProducts = {bundle_json};
    const baseProduct = {base_product_json};
    
    let selectedProducts = bundleProducts.filter(p => p.isSelected).map(p => p.id);
    let isMinimized = false;
    
    function init() {{
        renderBundleList();
        detectOriginalAddToCart();
    }}
    
    function detectOriginalAddToCart() {{
        const realButtons = document.querySelectorAll(
            'button[data-track-click*="add-to-cart"], ' +
            'button.add-to-cart, ' +
            'button[aria-label*="Add to Cart"], ' +
            'a[href*="cart"]'
        );
        
        realButtons.forEach(btn => {{
            btn.addEventListener('click', function(e) {{
                localStorage.setItem('lgBaseProductAdded', JSON.stringify({{
                    baseProduct: baseProduct,
                    timestamp: new Date().toISOString()
                }}));
                console.log('✅ Base product added');
            }});
        }});
    }}
    
    function renderBundleList() {{
        const container = document.getElementById('lgBundleList');
        if (!container) return;
        
        container.innerHTML = bundleProducts.map(product => {{
            const isSelected = selectedProducts.includes(product.id);
            const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
            
            return `
                <div class="lg-bundle-item ${{isSelected ? 'selected' : ''}}" onclick="LGBundle.toggleProduct('${{product.id}}')">
                    <div class="lg-checkbox ${{isSelected ? 'checked' : ''}}"></div>
                    <img src="${{product.imageUrl}}" alt="${{product.name}}" class="lg-item-image">
                    <div class="lg-item-info">
                        <div class="lg-item-name">${{product.name}}</div>
                        <div class="lg-item-category">${{product.category}}</div>
                        <div class="lg-item-price">
                            <span class="lg-original-price">${{product.originalPrice.toFixed(2)}}</span>
                            <span class="lg-discount-price">${{discountedPrice.toFixed(2)}}</span>
                            <span class="lg-discount-badge">${{product.discountPercent.toFixed(1)}}% OFF</span>
                        </div>
                    </div>
                </div>
            `;
        }}).join('');
    }}
    
    function toggleProduct(productId) {{
        const index = selectedProducts.indexOf(productId);
        if (index > -1) {{
            selectedProducts.splice(index, 1);
        }} else {{
            selectedProducts.push(productId);
        }}
        renderBundleList();
    }}
    
    function toggleWidget() {{
        const widget = document.getElementById('lgBundleWidget');
        const toggleBtn = document.getElementById('lgToggleBtn');
        const content = document.getElementById('lgWidgetContent');
        const actions = document.querySelector('.lg-widget-actions');
        const info = document.querySelector('.lg-widget-info');
        
        isMinimized = !isMinimized;
        
        if (isMinimized) {{
            widget.classList.add('minimized');
            toggleBtn.textContent = '+';
            content.style.display = 'none';
            actions.style.display = 'none';
            info.style.display = 'none';
        }} else {{
            widget.classList.remove('minimized');
            toggleBtn.textContent = '−';
            content.style.display = 'block';
            actions.style.display = 'block';
            info.style.display = 'block';
        }}
    }}
    
    function addToCart() {{
        if (selectedProducts.length === 0) {{
            alert('Please select at least one bundle product');
            return;
        }}
        
        const selectedItems = bundleProducts.filter(p => selectedProducts.includes(p.id));
        
        // Save to localStorage
        localStorage.setItem('lgBundleSelection', JSON.stringify({{
            baseProduct: baseProduct,
            bundleProducts: selectedItems,
            timestamp: new Date().toISOString()
        }}));
        
        // Log
        selectedItems.forEach(product => {{
            console.log(`Adding to cart: ${{product.name}}`);
        }});
        
        // Navigate to local Cart page
        const cartFile = '{selected_base_model}_Cart_with_widget.html';
        
        // Extract current path
        const currentPath = window.location.href.substring(0, window.location.href.lastIndexOf('/'));
        const cartUrl = currentPath + '/' + cartFile;
        
        console.log('Navigating to:', cartUrl);
        
        alert(`✅ Added ${{selectedItems.length}} bundle product(s)!\\n\\nBase: ${{baseProduct.name}}\\nBundle: ${{selectedItems.map(p => p.name).join(', ')}}\\n\\n→ Opening cart page...`);
        
        // Navigate to Cart page
        window.location.href = cartUrl;
    }}
    
    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', init);
    }} else {{
        init();
    }}
    
    return {{ toggleProduct, toggleWidget, addToCart }};
}})();
</script>
'''
    
    return widget_html
    """
    Generate bundle widget HTML for PDP page (local Cart page integration)
    """
    
    if 'selected_products_from_chart' not in st.session_state or len(st.session_state.selected_products_from_chart) == 0:
        bundle_data = []
    else:
        bundle_data = []
        
        for model_code in st.session_state.selected_products_from_chart:
            try:
                # Find product info from Association_master.csv
                assoc_row = df_filtered[
                    (df_filtered['Base_Model'].str.upper() == selected_base_model.upper()) &
                    (df_filtered['Rec_Model'].str.upper() == model_code.upper())
                ]
                
                if len(assoc_row) == 0:
                    continue
                
                row = assoc_row.iloc[0]
                
                # Calculate price
                order_qty = float(row.get('Rec_Order_Qty', 0))
                if order_qty == 0:
                    order_qty = float(row.get('Rec_Sales_Qty', 0))
                
                net_sales = float(row.get('Rec_Net_Sales', 0))
                original_price = net_sales / order_qty if order_qty > 0 else 0
                
                # Get discount from CSV
                optimal_discount = float(row.get('Optimal_Discount', 0)) if pd.notna(row.get('Optimal_Discount')) else 0
                
                # Convert to percentage (if in 0-1 range)
                if optimal_discount < 1 and optimal_discount > 0:
                    discount_percent = optimal_discount * 100
                else:
                    discount_percent = optimal_discount
                
                # Ensure non-negative discount
                discount_percent = max(0, discount_percent)
                
                # Purchase rate - get Confidence correctly
                confidence = float(row.get('Confidence', 0))
                # Check if Confidence is in decimal (0-1) or percentage (0-100)
                if confidence <= 1:
                    purchase_rate = round(confidence * 100, 1)
                else:
                    purchase_rate = round(confidence, 1)
                
                print(f"DEBUG - {model_code}: Confidence={confidence}, Purchase Rate={purchase_rate}%")
                
                # Category
                category = str(row.get('Rec_Lv4', 'N/A')).upper()
                
                # Image
                image_url = get_product_image(model_code, image_dict)
                if not image_url:
                    image_url = f'https://via.placeholder.com/80x80?text={model_code[:10]}'
                
                bundle_data.append({
                    'id': model_code,
                    'name': str(model_code).upper(),
                    'category': category,
                    'imageUrl': image_url,
                    'originalPrice': round(original_price, 2),
                    'discountPercent': round(discount_percent, 2),
                    'purchaseRate': purchase_rate,
                    'isSelected': True
                })
                
            except Exception as e:
                print(f"Error processing {model_code}: {str(e)}")
                continue
    
    bundle_json = json.dumps(bundle_data, indent=4, ensure_ascii=False)
    
    base_product_json = json.dumps({
        'id': selected_base_model,
        'name': selected_base_model.upper(),
        'price': round(base_asp, 2)
    }, indent=4)
    
    # PDP widget HTML
    widget_html = f'''
<!-- LG Bundle Widget - PDP (Local Cart Integration) -->
<style>
/* Widget container */
.lg-bundle-widget {{
    position: fixed !important;
    bottom: 20px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: white;
    border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    z-index: 9999999999 !important;
    overflow: hidden;
    transition: all 0.3s ease;
    font-family: 'LG Smart UI', Arial, sans-serif;
}}

.lg-bundle-widget.minimized {{
    width: 60px;
    height: 60px;
}}

.lg-widget-header {{
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    cursor: pointer;
    user-select: none;
}}

.lg-widget-title {{
    font-size: 18px;
    font-weight: bold;
}}

.lg-widget-toggle {{
    background: none;
    border: none;
    color: white;
    font-size: 24px;
    cursor: pointer;
    padding: 0;
    width: 30px;
    height: 30px;
}}

.lg-widget-content {{
    max-height: 450px;
    overflow-y: auto;
    padding: 16px;
    background: #fafafa;
}}

.lg-widget-info {{
    padding: 12px 16px;
    background: #f0f0f0;
    border-bottom: 1px solid #e0e0e0;
    text-align: center;
    font-size: 13px;
    color: #666;
}}

.lg-widget-info strong {{
    color: #A50034;
    font-weight: 600;
}}

.lg-widget-content::-webkit-scrollbar {{
    width: 6px;
}}

.lg-widget-content::-webkit-scrollbar-thumb {{
    background: #A50034;
    border-radius: 3px;
}}

.lg-bundle-item {{
    display: flex;
    gap: 12px;
    padding: 12px;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    margin-bottom: 12px;
    cursor: pointer;
    transition: all 0.2s;
    background: white;
}}

.lg-bundle-item:hover {{
    border-color: #A50034;
    box-shadow: 0 2px 8px rgba(165,0,52,0.1);
    transform: translateY(-2px);
}}

.lg-bundle-item.selected {{
    border-color: #A50034;
    background: #FFF5F7;
}}

.lg-item-image {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
}}

.lg-item-info {{
    flex: 1;
}}

.lg-item-name {{
    font-weight: 600;
    font-size: 14px;
    margin-bottom: 4px;
    color: #333;
}}

.lg-item-category {{
    color: #666;
    font-size: 12px;
    margin-bottom: 8px;
}}

.lg-item-price {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
    flex-wrap: wrap;
}}

.lg-original-price {{
    text-decoration: line-through;
    color: #999;
    font-size: 13px;
}}

.lg-discount-price {{
    color: #A50034;
    font-weight: bold;
    font-size: 16px;
}}

.lg-discount-badge {{
    background: #A50034;
    color: white;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
}}

.lg-checkbox {{
    width: 20px;
    height: 20px;
    border: 2px solid #A50034;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    transition: all 0.2s;
}}

.lg-checkbox.checked {{
    background: #A50034;
}}

.lg-checkbox.checked::after {{
    content: '✓';
    color: white;
    font-size: 14px;
    font-weight: bold;
}}

.lg-widget-actions {{
    padding: 16px;
    border-top: 1px solid #e0e0e0;
    background: white;
}}

.lg-add-to-cart-btn {{
    width: 100%;
    background: #A50034;
    color: white;
    border: none;
    padding: 14px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

.lg-add-to-cart-btn:hover {{
    background: #8B0028;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(165,0,52,0.3);
}}

.lg-add-to-cart-btn:disabled {{
    background: #ccc;
    cursor: not-allowed;
}}

@media (max-width: 768px) {{
    .lg-bundle-widget {{
        width: 90vw !important;
        max-width: 400px;
        bottom: 10px !important;
        right: 5vw !important;
    }}
}}

.lg-bundle-widget.minimized .lg-widget-header {{
    padding: 10px;
    justify-content: center;
}}

.lg-bundle-widget.minimized .lg-widget-title {{
    display: none;
}}

.lg-bundle-widget.minimized .lg-widget-toggle {{
    font-size: 30px;
}}
</style>

<div class="lg-bundle-widget" id="lgBundleWidget">
    <div class="lg-widget-header" onclick="LGBundle.toggleWidget()">
        <div class="lg-widget-title">🎁 Bundle Offers</div>
        <button class="lg-widget-toggle" id="lgToggleBtn">−</button>
    </div>
    
    <div class="lg-widget-info" id="lgWidgetInfo">
        👥 <strong id="lgPurchaseRate">--</strong> customers buy these together
    </div>
    
    <div class="lg-widget-content" id="lgWidgetContent">
        <div id="lgBundleList"></div>
    </div>
    
    <div class="lg-widget-actions">
        <button class="lg-add-to-cart-btn" onclick="LGBundle.addToCart()">
            Add Bundle to Cart
        </button>
    </div>
</div>

<script>
const LGBundle = (function() {{
    const bundleProducts = {bundle_json};
    const baseProduct = {base_product_json};
    
    let selectedProducts = bundleProducts.filter(p => p.isSelected).map(p => p.id);
    let isMinimized = false;
    
    function init() {{
        renderBundleList();
        updatePurchaseRate();
        detectOriginalAddToCart();
    }}
    
    function updatePurchaseRate() {{
        if (bundleProducts.length === 0) return;
        
        // Calculate average purchase rate from selected products
        const selectedItems = bundleProducts.filter(p => selectedProducts.includes(p.id));
        if (selectedItems.length === 0) {{
            document.getElementById('lgPurchaseRate').textContent = '--';
            return;
        }}
        
        const avgRate = selectedItems.reduce((sum, p) => sum + p.purchaseRate, 0) / selectedItems.length;
        document.getElementById('lgPurchaseRate').textContent = avgRate.toFixed(1) + '%';
    }}
    
    function detectOriginalAddToCart() {{
        const realButtons = document.querySelectorAll(
            'button[data-track-click*="add-to-cart"], ' +
            'button.add-to-cart, ' +
            'button[aria-label*="Add to Cart"], ' +
            'a[href*="cart"]'
        );
        
        realButtons.forEach(btn => {{
            btn.addEventListener('click', function(e) {{
                localStorage.setItem('lgBaseProductAdded', JSON.stringify({{
                    baseProduct: baseProduct,
                    timestamp: new Date().toISOString()
                }}));
                console.log('✅ Base product added');
            }});
        }});
    }}
    
    function renderBundleList() {{
        const container = document.getElementById('lgBundleList');
        if (!container) return;
        
        container.innerHTML = bundleProducts.map(product => {{
            const isSelected = selectedProducts.includes(product.id);
            const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
            
            return `
                <div class="lg-bundle-item ${{isSelected ? 'selected' : ''}}" onclick="LGBundle.toggleProduct('${{product.id}}')">
                    <div class="lg-checkbox ${{isSelected ? 'checked' : ''}}"></div>
                    <img src="${{product.imageUrl}}" alt="${{product.name}}" class="lg-item-image">
                    <div class="lg-item-info">
                        <div class="lg-item-name">${{product.name}}</div>
                        <div class="lg-item-category">${{product.category}}</div>
                        <div class="lg-item-price">
                            <span class="lg-original-price">${{product.originalPrice.toFixed(2)}}</span>
                            <span class="lg-discount-price">${{discountedPrice.toFixed(2)}}</span>
                            <span class="lg-discount-badge">${{product.discountPercent.toFixed(1)}}% OFF</span>
                        </div>
                        <div class="lg-purchase-rate">👥 ${{product.purchaseRate}}% buy together</div>
                    </div>
                </div>
            `;
        }}).join('');
    }}
    
    function toggleProduct(productId) {{
        const index = selectedProducts.indexOf(productId);
        if (index > -1) {{
            selectedProducts.splice(index, 1);
        }} else {{
            selectedProducts.push(productId);
        }}
        renderBundleList();
        updatePurchaseRate();
    }}
    
    function toggleWidget() {{
        const widget = document.getElementById('lgBundleWidget');
        const toggleBtn = document.getElementById('lgToggleBtn');
        const content = document.getElementById('lgWidgetContent');
        const actions = document.querySelector('.lg-widget-actions');
        
        isMinimized = !isMinimized;
        
        if (isMinimized) {{
            widget.classList.add('minimized');
            toggleBtn.textContent = '+';
            content.style.display = 'none';
            actions.style.display = 'none';
        }} else {{
            widget.classList.remove('minimized');
            toggleBtn.textContent = '−';
            content.style.display = 'block';
            actions.style.display = 'block';
        }}
    }}
    
    function addToCart() {{
        if (selectedProducts.length === 0) {{
            alert('Please select at least one bundle product');
            return;
        }}
        
        const selectedItems = bundleProducts.filter(p => selectedProducts.includes(p.id));
        
        // Save to localStorage
        localStorage.setItem('lgBundleSelection', JSON.stringify({{
            baseProduct: baseProduct,
            bundleProducts: selectedItems,
            timestamp: new Date().toISOString()
        }}));
        
        // Log
        selectedItems.forEach(product => {{
            console.log(`Adding to cart: ${{product.name}}`);
        }});
        
        // Navigate to local Cart page
        const cartFile = '{selected_base_model}_Cart_with_widget.html';
        
        // Extract current path
        const currentPath = window.location.href.substring(0, window.location.href.lastIndexOf('/'));
        const cartUrl = currentPath + '/' + cartFile;
        
        console.log('Navigating to:', cartUrl);
        
        alert(`✅ Added ${{selectedItems.length}} bundle product(s)!\\n\\nBase: ${{baseProduct.name}}\\nBundle: ${{selectedItems.map(p => p.name).join(', ')}}\\n\\n→ Opening cart page...`);
        
        // Navigate to Cart page
        window.location.href = cartUrl;
    }}
    
    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', init);
    }} else {{
        init();
    }}
    
    return {{ toggleProduct, toggleWidget, addToCart }};
}})();
</script>
'''
    
    return widget_html
    """
    Generate bundle widget HTML for PDP page (local Cart page integration)
    """
    
    if 'selected_products_from_chart' not in st.session_state or len(st.session_state.selected_products_from_chart) == 0:
        bundle_data = []
    else:
        bundle_data = []
        
        for model_code in st.session_state.selected_products_from_chart:
            try:
                # Find product info from Association_master.csv
                assoc_row = df_filtered[
                    (df_filtered['Base_Model'].str.upper() == selected_base_model.upper()) &
                    (df_filtered['Rec_Model'].str.upper() == model_code.upper())
                ]
                
                if len(assoc_row) == 0:
                    continue
                
                row = assoc_row.iloc[0]
                
                # Calculate price
                order_qty = float(row.get('Rec_Order_Qty', 0))
                if order_qty == 0:
                    order_qty = float(row.get('Rec_Sales_Qty', 0))
                
                net_sales = float(row.get('Rec_Net_Sales', 0))
                original_price = net_sales / order_qty if order_qty > 0 else 0
                
                # Calculate dynamic discount rate
                base_marginal_profit = float(base_product_data.get('Marginal_Profit', 0))
                base_net_sales = float(base_product_data.get('Net_Sales', 0))
                rec_marginal_profit = float(row.get('Rec_Marginal_Profit', 0))
                rec_net_sales = float(row.get('Rec_Net_Sales', 0))
                
                lift = float(row.get('Lift', 0))
                confidence = float(row.get('Confidence', 0))
                
                # Expected MP
                total_mp = base_marginal_profit + rec_marginal_profit
                total_sales = base_net_sales + rec_net_sales
                expected_mp = (total_mp / total_sales * 100) if total_sales > 0 else 0
                
                # Expected Add.Sales
                expected_add_sales = (lift - 1) * convert_to_percent(confidence)
                
                # Expected Add.Discount
                target_margin_value = st.session_state.get('target_margin', base_margin_pct)
                expected_add_discount = ((expected_mp - target_margin_value) + 
                                        (expected_add_sales * expected_mp / 100))
                
                discount_percent = max(0, expected_add_discount)
                
                # Purchase rate
                purchase_rate = round(convert_to_percent(confidence), 1)
                
                # Category
                category = str(row.get('Rec_Lv4', 'N/A')).upper()
                
                # Image
                image_url = get_product_image(model_code, image_dict)
                if not image_url:
                    image_url = f'https://via.placeholder.com/80x80?text={model_code[:10]}'
                
                bundle_data.append({
                    'id': model_code,
                    'name': str(model_code).upper(),
                    'category': category,
                    'imageUrl': image_url,
                    'originalPrice': round(original_price, 2),
                    'discountPercent': round(discount_percent, 2),
                    'purchaseRate': purchase_rate,
                    'isSelected': True
                })
                
            except Exception as e:
                print(f"Error processing {model_code}: {str(e)}")
                continue
    
    bundle_json = json.dumps(bundle_data, indent=4, ensure_ascii=False)
    
    base_product_json = json.dumps({
        'id': selected_base_model,
        'name': selected_base_model.upper(),
        'price': round(base_asp, 2)
    }, indent=4)
    
    # PDP widget HTML
    widget_html = f'''
<!-- LG Bundle Widget - PDP (Local Cart Integration) -->
<style>
/* Widget container */
.lg-bundle-widget {{
    position: fixed !important;
    bottom: 20px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: white;
    border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    z-index: 9999999999 !important;
    overflow: hidden;
    transition: all 0.3s ease;
    font-family: 'LG Smart UI', Arial, sans-serif;
}}

.lg-bundle-widget.minimized {{
    width: 60px;
    height: 60px;
}}

.lg-widget-header {{
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    cursor: pointer;
    user-select: none;
}}

.lg-widget-title {{
    font-size: 18px;
    font-weight: bold;
}}

.lg-widget-toggle {{
    background: none;
    border: none;
    color: white;
    font-size: 24px;
    cursor: pointer;
    padding: 0;
    width: 30px;
    height: 30px;
}}

.lg-widget-content {{
    max-height: 450px;
    overflow-y: auto;
    padding: 16px;
    background: #fafafa;
}}

.lg-widget-content::-webkit-scrollbar {{
    width: 6px;
}}

.lg-widget-content::-webkit-scrollbar-thumb {{
    background: #A50034;
    border-radius: 3px;
}}

.lg-bundle-item {{
    display: flex;
    gap: 12px;
    padding: 12px;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    margin-bottom: 12px;
    cursor: pointer;
    transition: all 0.2s;
    background: white;
}}

.lg-bundle-item:hover {{
    border-color: #A50034;
    box-shadow: 0 2px 8px rgba(165,0,52,0.1);
    transform: translateY(-2px);
}}

.lg-bundle-item.selected {{
    border-color: #A50034;
    background: #FFF5F7;
}}

.lg-item-image {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
}}

.lg-item-info {{
    flex: 1;
}}

.lg-item-name {{
    font-weight: 600;
    font-size: 14px;
    margin-bottom: 4px;
    color: #333;
}}

.lg-item-category {{
    color: #666;
    font-size: 12px;
    margin-bottom: 8px;
}}

.lg-item-price {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
    flex-wrap: wrap;
}}

.lg-original-price {{
    text-decoration: line-through;
    color: #999;
    font-size: 13px;
}}

.lg-discount-price {{
    color: #A50034;
    font-weight: bold;
    font-size: 16px;
}}

.lg-discount-badge {{
    background: #A50034;
    color: white;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
}}

.lg-purchase-rate {{
    font-size: 12px;
    color: #666;
}}

.lg-checkbox {{
    width: 20px;
    height: 20px;
    border: 2px solid #A50034;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    transition: all 0.2s;
}}

.lg-checkbox.checked {{
    background: #A50034;
}}

.lg-checkbox.checked::after {{
    content: '✓';
    color: white;
    font-size: 14px;
    font-weight: bold;
}}

.lg-widget-actions {{
    padding: 16px;
    border-top: 1px solid #e0e0e0;
    background: white;
}}

.lg-add-to-cart-btn {{
    width: 100%;
    background: #A50034;
    color: white;
    border: none;
    padding: 14px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

.lg-add-to-cart-btn:hover {{
    background: #8B0028;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(165,0,52,0.3);
}}

.lg-add-to-cart-btn:disabled {{
    background: #ccc;
    cursor: not-allowed;
}}

@media (max-width: 768px) {{
    .lg-bundle-widget {{
        width: 90vw !important;
        max-width: 400px;
        bottom: 10px !important;
        right: 5vw !important;
    }}
}}

.lg-bundle-widget.minimized .lg-widget-header {{
    padding: 10px;
    justify-content: center;
}}

.lg-bundle-widget.minimized .lg-widget-title {{
    display: none;
}}

.lg-bundle-widget.minimized .lg-widget-toggle {{
    font-size: 30px;
}}
</style>

<div class="lg-bundle-widget" id="lgBundleWidget">
    <div class="lg-widget-header" onclick="LGBundle.toggleWidget()">
        <div class="lg-widget-title">🎁 Bundle Offers</div>
        <button class="lg-widget-toggle" id="lgToggleBtn">−</button>
    </div>
    
    <div class="lg-widget-content" id="lgWidgetContent">
        <div id="lgBundleList"></div>
    </div>
    
    <div class="lg-widget-actions">
        <button class="lg-add-to-cart-btn" onclick="LGBundle.addToCart()">
            Add Bundle to Cart
        </button>
    </div>
</div>

<script>
const LGBundle = (function() {{
    const bundleProducts = {bundle_json};
    const baseProduct = {base_product_json};
    
    let selectedProducts = bundleProducts.filter(p => p.isSelected).map(p => p.id);
    let isMinimized = false;
    
    function init() {{
        renderBundleList();
        detectOriginalAddToCart();
    }}
    
    function detectOriginalAddToCart() {{
        const realButtons = document.querySelectorAll(
            'button[data-track-click*="add-to-cart"], ' +
            'button.add-to-cart, ' +
            'button[aria-label*="Add to Cart"], ' +
            'a[href*="cart"]'
        );
        
        realButtons.forEach(btn => {{
            btn.addEventListener('click', function(e) {{
                localStorage.setItem('lgBaseProductAdded', JSON.stringify({{
                    baseProduct: baseProduct,
                    timestamp: new Date().toISOString()
                }}));
                console.log('✅ Base product added');
            }});
        }});
    }}
    
    function renderBundleList() {{
        const container = document.getElementById('lgBundleList');
        if (!container) return;
        
        container.innerHTML = bundleProducts.map(product => {{
            const isSelected = selectedProducts.includes(product.id);
            const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
            
            return `
                <div class="lg-bundle-item ${{isSelected ? 'selected' : ''}}" onclick="LGBundle.toggleProduct('${{product.id}}')">
                    <div class="lg-checkbox ${{isSelected ? 'checked' : ''}}"></div>
                    <img src="${{product.imageUrl}}" alt="${{product.name}}" class="lg-item-image">
                    <div class="lg-item-info">
                        <div class="lg-item-name">${{product.name}}</div>
                        <div class="lg-item-category">${{product.category}}</div>
                        <div class="lg-item-price">
                            <span class="lg-original-price">${{product.originalPrice.toFixed(2)}}</span>
                            <span class="lg-discount-price">${{discountedPrice.toFixed(2)}}</span>
                            <span class="lg-discount-badge">${{product.discountPercent.toFixed(1)}}% OFF</span>
                        </div>
                        <div class="lg-purchase-rate">👥 ${{product.purchaseRate}}% buy together</div>
                    </div>
                </div>
            `;
        }}).join('');
    }}
    
    function toggleProduct(productId) {{
        const index = selectedProducts.indexOf(productId);
        if (index > -1) {{
            selectedProducts.splice(index, 1);
        }} else {{
            selectedProducts.push(productId);
        }}
        renderBundleList();
    }}
    
    function toggleWidget() {{
        const widget = document.getElementById('lgBundleWidget');
        const toggleBtn = document.getElementById('lgToggleBtn');
        const content = document.getElementById('lgWidgetContent');
        const actions = document.querySelector('.lg-widget-actions');
        
        isMinimized = !isMinimized;
        
        if (isMinimized) {{
            widget.classList.add('minimized');
            toggleBtn.textContent = '+';
            content.style.display = 'none';
            actions.style.display = 'none';
        }} else {{
            widget.classList.remove('minimized');
            toggleBtn.textContent = '−';
            content.style.display = 'block';
            actions.style.display = 'block';
        }}
    }}
    
    function addToCart() {{
        if (selectedProducts.length === 0) {{
            alert('Please select at least one bundle product');
            return;
        }}
        
        const selectedItems = bundleProducts.filter(p => selectedProducts.includes(p.id));
        
        // Save to localStorage
        localStorage.setItem('lgBundleSelection', JSON.stringify({{
            baseProduct: baseProduct,
            bundleProducts: selectedItems,
            timestamp: new Date().toISOString()
        }}));
        
        // Log
        selectedItems.forEach(product => {{
            console.log(`Adding to cart: ${{product.name}}`);
        }});
        
        // Navigate to local Cart page
        const cartFile = '{selected_base_model}_Cart_with_widget.html';
        
        // Extract current path
        const currentPath = window.location.href.substring(0, window.location.href.lastIndexOf('/'));
        const cartUrl = currentPath + '/' + cartFile;
        
        console.log('Navigating to:', cartUrl);
        
        alert(`✅ Added ${{selectedItems.length}} bundle product(s)!\\n\\nBase: ${{baseProduct.name}}\\nBundle: ${{selectedItems.map(p => p.name).join(', ')}}\\n\\n→ Opening cart page...`);
        
        // Navigate to Cart page
        window.location.href = cartUrl;
    }}
    
    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', init);
    }} else {{
        init();
    }}
    
    return {{ toggleProduct, toggleWidget, addToCart }};
}})();
</script>
'''
    
    return widget_html

def generate_atc_widget_html():
    """
    Generate bundle widget HTML for Cart page (for insertion into original page)
    """
    
    widget_html = '''
<!-- LG Bundle Widget - Cart Page -->
<style>
.lg-atc-widget {
    position: fixed !important;
    top: 80px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: #FFF5F7;
    border: 3px solid #A50034;
    border-radius: 12px;
    padding: 20px;
    z-index: 999999 !important;
    box-shadow: 0 8px 24px rgba(165,0,52,0.25);
    overflow-y: auto;
    font-family: 'LG Smart UI', Arial, sans-serif;
}

.lg-atc-header {
    font-size: 22px;
    font-weight: bold;
    color: #A50034;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
    border-bottom: 2px solid #A50034;
    padding-bottom: 10px;
}

.lg-atc-item {
    display: flex;
    gap: 15px;
    padding: 15px;
    background: white;
    border-radius: 8px;
    margin-bottom: 12px;
    border: 2px solid #e0e0e0;
    transition: all 0.2s;
}

.lg-atc-item:hover {
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    transform: translateY(-2px);
}

.lg-atc-image {
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
    border: 1px solid #e0e0e0;
}

.lg-atc-info {
    flex: 1;
}

.lg-atc-name {
    font-weight: 600;
    margin-bottom: 6px;
    color: #333;
    font-size: 15px;
}

.lg-atc-category {
    color: #666;
    font-size: 13px;
    margin-bottom: 8px;
}

.lg-atc-price {
    color: #A50034;
    font-weight: bold;
    font-size: 17px;
    margin-bottom: 4px;
}

.lg-atc-original {
    text-decoration: line-through;
    color: #999;
    font-size: 14px;
    margin-right: 8px;
}

.lg-atc-badge {
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    display: inline-block;
    margin-top: 6px;
    font-weight: 600;
}

.lg-atc-empty {
    text-align: center;
    padding: 40px 20px;
    color: #999;
    font-size: 15px;
}

@media (max-width: 768px) {
    .lg-atc-widget {
        top: 60px !important;
        right: 10px !important;
        left: 10px !important;
        width: auto !important;
    }
}
</style>

<div class="lg-atc-widget" id="lgATCWidget">
    <div class="lg-atc-header">
        🎁 Your Bundle Selection
    </div>
    <div id="lgATCContent"></div>
</div>

<script>
const LGATCBundle = (function() {
    function init() {
        const baseData = localStorage.getItem('lgBaseProductAdded');
        const bundleData = localStorage.getItem('lgBundleSelection');
        
        if (!bundleData && !baseData) {
            document.getElementById('lgATCWidget').style.display = 'none';
            return;
        }
        
        let data = {};
        if (bundleData) {
            data = JSON.parse(bundleData);
        } else if (baseData) {
            const base = JSON.parse(baseData);
            data = {
                baseProduct: base.baseProduct,
                bundleProducts: []
            };
        }
        
        renderBundleItems(data);
    }
    
    function renderBundleItems(data) {
        const container = document.getElementById('lgATCContent');
        if (!container) return;
        
        let html = '';
        
        // Base product
        if (data.baseProduct) {
            html += `
                <div class="lg-atc-item">
                    <div class="lg-atc-info">
                        <div class="lg-atc-name">${data.baseProduct.name}</div>
                        <div class="lg-atc-price">${data.baseProduct.price.toFixed(2)}</div>
                        <span class="lg-atc-badge">✓ Base Product</span>
                    </div>
                </div>
            `;
        }
        
        // Bundle products
        if (data.bundleProducts && data.bundleProducts.length > 0) {
            data.bundleProducts.forEach(product => {
                const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
                html += `
                    <div class="lg-atc-item">
                        <img src="${product.imageUrl}" alt="${product.name}" class="lg-atc-image">
                        <div class="lg-atc-info">
                            <div class="lg-atc-name">${product.name}</div>
                            <div class="lg-atc-category">${product.category}</div>
                            <div>
                                <span class="lg-atc-original">${product.originalPrice.toFixed(2)}</span>
                                <span class="lg-atc-price">${discountedPrice.toFixed(2)}</span>
                            </div>
                            <span class="lg-atc-badge">✓ Bundle: ${product.discountPercent.toFixed(1)}% OFF</span>
                        </div>
                    </div>
                `;
            });
        } else if (!data.baseProduct) {
            html += `
                <div class="lg-atc-empty">
                    No bundle products selected yet.
                </div>
            `;
        }
        
        container.innerHTML = html;
    }
    
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
    
    return { init };
})();
</script>
'''
    
    return widget_html

# -----------------------------------------------------------------------------
# Section 15: Selenium-based Real LG Website Automation
# -----------------------------------------------------------------------------
# Purpose:
#   1. Find Base Product PDP URL from model_image_us.csv
#   2. Access real webpage with Selenium and download HTML
#   3. Click "Add to Cart" button to add to cart
#   4. Capture cart page screenshot
#   5. Generate PDP widget that intercepts Add to Cart clicks
# 
# Required packages:
#   pip install selenium
#   pip install webdriver-manager
# 
# Modification Guide:
#   - Browser options: Modify chrome_options
#   - Wait time: Adjust WebDriverWait timeout
#   - Selectors: Change CSS selector, XPath
# -----------------------------------------------------------------------------

from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options
from selenium.common.exceptions import TimeoutException, NoSuchElementException
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.service import Service
import time
from pathlib import Path
import re
import json

def get_base_product_pdp_url(model_code):
    """
    Find Base Product PDP URL from model_image_us.csv
    
    Args:
        model_code: Base Product model code (e.g., 'LRFXS2503S')
    
    Returns:
        PDP URL string or None
    """
    try:
        img_df = pd.read_csv("model_image_us.csv")
        img_df.columns = img_df.columns.str.strip()
        
        # Filter by model code
        product_row = img_df[img_df['Model_Code'].str.upper() == model_code.upper()]
        
        if len(product_row) > 0:
            pdp_url = product_row.iloc[0].get('PDP_URL', None)
            
            if pd.notna(pdp_url) and str(pdp_url).startswith('http'):
                return str(pdp_url).strip()
        
        return None
        
    except Exception as e:
        print(f"❌ Error getting PDP URL: {str(e)}")
        return None

def setup_selenium_driver(headless=False):
    """
    Initialize Selenium WebDriver
    
    Args:
        headless: True to hide browser window, False to show
    
    Returns:
        WebDriver object
    """
    try:
        chrome_options = Options()
        
        if headless:
            chrome_options.add_argument('--headless=new')
        
        # Basic options
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        chrome_options.add_argument('--remote-debugging-port=9222')
        
        # Prevent automation detection
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        
        # Create WebDriver
        service = Service(ChromeDriverManager(chrome_type="google-chrome").install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        
        # Bypass automation detection
        driver.execute_cdp_cmd('Page.addScriptToEvaluateOnNewDocument', {
            'source': '''
                Object.defineProperty(navigator, 'webdriver', {
                    get: () => undefined
                })
            '''
        })
        
        print("✅ Selenium WebDriver initialized")
        return driver
        
    except Exception as e:
        print(f"❌ Error setting up WebDriver: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def download_pdp_with_selenium(url, save_dir="webclone", headless=False):
    """
    Access PDP page with Selenium and download HTML (remove security tags)
    
    Args:
        url: PDP URL
        save_dir: Save directory
        headless: Hide browser window
    
    Returns:
        dict: {
            'success': bool,
            'filename': str,
            'html_content': str,
            'screenshot_path': str,
            'message': str
        }
    """
    driver = None
    
    try:
        # Create directory
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        # Initialize WebDriver
        driver = setup_selenium_driver(headless=headless)
        
        if not driver:
            return {
                'success': False,
                'filename': None,
                'html_content': None,
                'screenshot_path': None,
                'message': 'Failed to initialize WebDriver'
            }
        
        # Access page
        print(f"📥 Loading page: {url}")
        
        driver.set_page_load_timeout(15)
        
        try:
            driver.get(url)
        except Exception as e:
            print(f"⚠️ Page load warning (continuing): {str(e)}")
        
        # Wait for page load
        time.sleep(3)
        
        # Get HTML
        html_content = driver.page_source
        
        # Remove problematic meta tags
        html_content = re.sub(r'<meta[^>]*ps-account[^>]*>', '', html_content, flags=re.IGNORECASE)
        html_content = re.sub(r'<meta[^>]*Content-Security-Policy[^>]*>', '', html_content, flags=re.IGNORECASE)
        html_content = re.sub(r'<meta[^>]*http-equiv[^>]*CSP[^>]*>', '', html_content, flags=re.IGNORECASE)
        
        # Add Base URL (auto-resolve relative paths)
        if '<head>' in html_content:
            base_tag = '<base href="https://www.lg.com/">'
            html_content = html_content.replace('<head>', f'<head>\n{base_tag}', 1)
        
        # Convert relative paths to absolute paths
        html_content = html_content.replace('src="/', 'src="https://www.lg.com/')
        html_content = html_content.replace('href="/', 'href="https://www.lg.com/')
        html_content = html_content.replace("src='/", "src='https://www.lg.com/")
        html_content = html_content.replace("href='/", "href='https://www.lg.com/")
        
        # Generate filename
        model_name = url.split('/')[-1]
        filename = f"{model_name}_PDP.html"
        full_path = save_path / filename
        
        # Save HTML
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"✅ Downloaded: {filename}")
        
        return {
            'success': True,
            'filename': filename,
            'html_content': html_content,
            'screenshot_path': None,
            'message': f'Successfully downloaded {filename}'
        }
        
    except Exception as e:
        return {
            'success': False,
            'filename': None,
            'html_content': None,
            'screenshot_path': None,
            'message': f'Error: {str(e)}'
        }
    finally:
        if driver:
            driver.quit()
            print("🔒 WebDriver closed")

def add_to_cart_with_selenium(url, headless=False):
    """
    Access PDP with Selenium and click "Add to Cart" button
    
    Args:
        url: PDP URL
        headless: Hide browser window
    
    Returns:
        dict: {
            'success': bool,
            'cart_url': str,
            'message': str
        }
    """
    driver = None
    
    try:
        # Initialize WebDriver
        driver = setup_selenium_driver(headless=headless)
        
        if not driver:
            return {
                'success': False,
                'cart_url': None,
                'message': 'Failed to initialize WebDriver'
            }
        
        # Access PDP page
        print(f"📥 Loading PDP: {url}")
        driver.get(url)
        
        # Wait for page load
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        time.sleep(3)
        
        # Find "Add to Cart" button (try multiple selectors)
        add_to_cart_selectors = [
            "//button[contains(text(), 'Add to Cart')]",
            "//button[@aria-label='Add to Cart']",
            "//button[contains(@class, 'add-to-cart')]",
            "//a[contains(text(), 'Add to Cart')]",
            "button.add-to-cart",
            "button[data-track-click*='add-to-cart']"
        ]
        
        button_found = False
        
        for selector in add_to_cart_selectors:
            try:
                if selector.startswith('//'):
                    # XPath
                    button = WebDriverWait(driver, 5).until(
                        EC.element_to_be_clickable((By.XPATH, selector))
                    )
                else:
                    # CSS Selector
                    button = WebDriverWait(driver, 5).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )
                
                print(f"✅ Found 'Add to Cart' button with selector: {selector}")
                
                # Scroll to button
                driver.execute_script("arguments[0].scrollIntoView(true);", button)
                time.sleep(1)
                
                # Click
                button.click()
                print("✅ Clicked 'Add to Cart' button")
                
                button_found = True
                break
                
            except (TimeoutException, NoSuchElementException):
                continue
        
        if not button_found:
            return {
                'success': False,
                'cart_url': None,
                'message': 'Could not find "Add to Cart" button'
            }
        
        # Wait for cart page load
        time.sleep(3)
        
        # Check cart URL
        current_url = driver.current_url
        
        # Check if redirected to cart page
        if 'cart' in current_url.lower() or 'checkout' in current_url.lower():
            print(f"✅ Redirected to cart: {current_url}")
            
            return {
                'success': True,
                'cart_url': current_url,
                'message': 'Successfully added to cart and redirected'
            }
        else:
            # Manually navigate to cart page
            cart_url = 'https://www.lg.com/us/checkout/cart'
            driver.get(cart_url)
            time.sleep(3)
            
            print(f"✅ Manually navigated to cart: {cart_url}")
            
            return {
                'success': True,
                'cart_url': cart_url,
                'message': 'Added to cart, manually navigated to cart page'
            }
        
    except Exception as e:
        return {
            'success': False,
            'cart_url': None,
            'message': f'Error: {str(e)}'
        }
    finally:
        if driver:
            # Wait 5 seconds before closing (for result verification)
            time.sleep(5)
            driver.quit()
            print("🔒 WebDriver closed")

def download_cart_after_add_to_cart(pdp_url, save_dir="webclone", headless=False):
    """
    PDP에서 실제 Add to Cart 버튼 클릭 후 Cart 페이지 스크린샷 캡처
    (위젯이 삽입된 PDP의 원본 버튼 클릭 시 보여줄 배경 이미지)
    
    Args:
        pdp_url: Product Detail Page URL
        save_dir: 저장 디렉토리
        headless: 브라우저 숨김 여부
    
    Returns:
        dict: {
            'success': bool,
            'screenshot_path': str,
            'screenshot_filename': str,
            'cart_url': str,
            'message': str
        }
    """
    driver = None
    
    try:
        save_path = Path(save_dir)
        save_path.mkdir(exist_ok=True)
        
        driver = setup_selenium_driver(headless=headless)
        
        if not driver:
            return {
                'success': False,
                'screenshot_path': None,
                'screenshot_filename': None,
                'cart_url': None,
                'message': 'Failed to initialize WebDriver'
            }
        
        # 1. PDP 페이지 접속
        print(f"📥 Loading PDP: {pdp_url}")
        driver.get(pdp_url)
        
        # 페이지 로딩 대기
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.TAG_NAME, "body"))
        )
        time.sleep(3)
        
        # 2. 실제 "Add to Cart" 버튼 찾기 및 클릭
        add_to_cart_selectors = [
            "//button[contains(@class, 'MuiLoadingButton') and contains(., 'Add to Cart')]",
            "//button[contains(@class, 'MuiButton') and contains(., 'Add to Cart')]",
            "//button[@aria-label='Add to Cart']",
            "//button[contains(text(), 'Add to Cart')]",
            "//button[contains(@class, 'add-to-cart')]",
            "//a[contains(text(), 'Add to Cart')]",
            "button.add-to-cart",
            "button[data-track-click*='add-to-cart']",
            "//button[@id='btnAddToCart']"
        ]
        
        button_found = False
        
        for selector in add_to_cart_selectors:
            try:
                if selector.startswith('//'):
                    button = WebDriverWait(driver, 5).until(
                        EC.element_to_be_clickable((By.XPATH, selector))
                    )
                else:
                    button = WebDriverWait(driver, 5).until(
                        EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                    )
                
                print(f"✅ Found 'Add to Cart' button: {selector}")
                
                # 버튼으로 스크롤
                driver.execute_script("arguments[0].scrollIntoView({block: 'center'});", button)
                time.sleep(1)
                
                # 클릭
                button.click()
                print("✅ Clicked 'Add to Cart' button")
                
                button_found = True
                break
                
            except (TimeoutException, NoSuchElementException):
                continue
        
        if not button_found:
            print("⚠️ Could not find Add to Cart button, trying to navigate to cart directly")
        
        # 3. Cart 페이지로 이동 대기
        time.sleep(5)
        
        current_url = driver.current_url
        print(f"📍 Current URL after click: {current_url}")
        
        # Cart 페이지가 아니면 직접 이동
        if 'cart' not in current_url.lower() and 'checkout' not in current_url.lower():
            print("🔄 Manually navigating to cart page...")
            driver.get('https://www.lg.com/us/checkout/cart')
            time.sleep(5)
            current_url = driver.current_url
        
        # JavaScript 실행 완료 대기
        try:
            WebDriverWait(driver, 15).until(
                lambda d: d.execute_script('return document.readyState') == 'complete'
            )
        except:
            print("⚠️ Timeout waiting for page load, continuing anyway...")
        
        time.sleep(3)
        
        print(f"✅ Final Cart URL: {current_url}")
        
        # 4. Cart 페이지 전체 스크린샷 캡처
        screenshot_filename = 'cart_page_screenshot.png'
        screenshot_path = save_path / screenshot_filename
        
        try:
            # 스크롤 최상단으로
            driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(2)
            
            # 페이지 전체 높이 가져오기
            page_height = driver.execute_script("""
                let body = document.body;
                let html = document.documentElement;
                return Math.max(
                    body.scrollHeight, body.offsetHeight,
                    html.clientHeight, html.scrollHeight, html.offsetHeight
                );
            """)
            
            print(f"📐 Page height detected: {page_height}px")
            
            # 브라우저 창 크기를 페이지 전체 높이로 설정
            viewport_height = min(page_height + 100, 15000)
            driver.set_window_size(1920, viewport_height)
            time.sleep(3)
            
            # 한 번 더 스크롤 확인
            driver.execute_script("window.scrollTo(0, 0);")
            time.sleep(1)
            
            # 스크린샷 촬영
            success = driver.save_screenshot(str(screenshot_path))
            
            if success and screenshot_path.exists():
                file_size = screenshot_path.stat().st_size / 1024  # KB
                print(f"✅ Cart screenshot captured: {screenshot_filename}")
                print(f"   - Size: {viewport_height}px height, {file_size:.1f}KB")
            else:
                print(f"❌ Screenshot capture failed or file not found")
                raise Exception("Failed to save screenshot")
                
        except Exception as e:
            print(f"❌ Screenshot error: {str(e)}")
            # 실패해도 경고만 하고 계속 진행
            import traceback
            traceback.print_exc()
        
        print(f"✅ Cart screenshot captured: {screenshot_filename}")
        print(f"Cart URL: {current_url}")
        
        return {
            'success': True,
            'screenshot_path': str(screenshot_path),
            'screenshot_filename': screenshot_filename,
            'cart_url': current_url,
            'message': f'Successfully captured cart screenshot'
        }
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'screenshot_path': None,
            'screenshot_filename': None,
            'cart_url': None,
            'message': f'Error: {str(e)}\n{traceback.format_exc()}'
        }
    finally:
        if driver:
            time.sleep(2)
            driver.quit()
            print("🔒 WebDriver closed")

def generate_pdp_widget_with_cart_screenshot(base_model, bundle_data, screenshot_filename):
    """
    PDP 위젯 생성 (원본 Add to Cart 버튼 클릭 시 스크린샷 + ATC 위젯 표시)
    
    Args:
        base_model: Base product model code
        bundle_data: Bundle products data (list of dicts)
        screenshot_filename: Cart page screenshot filename
    
    Returns:
        HTML string for PDP widget with cart screenshot overlay
    """
    
    bundle_json = json.dumps(bundle_data, indent=4, ensure_ascii=False)
    
    widget_html = f'''
<!-- LG Bundle Widget - PDP with Cart Screenshot Overlay -->
<style>
/* Cart Screenshot Overlay (전체 화면) */
.lg-cart-overlay {{
    display: none;
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    background-size: cover;
    background-position: top center;
    background-repeat: no-repeat;
    z-index: 999999998 !important;
    overflow: auto;
}}

.lg-cart-overlay.active {{
    display: block;
}}

/* PDP Bundle Widget */
.lg-bundle-widget {{
    position: fixed !important;
    bottom: 20px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: white;
    border-radius: 12px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
    z-index: 9999999999 !important;
    overflow: hidden;
    transition: all 0.3s ease;
    font-family: 'LG Smart UI', Arial, sans-serif;
}}

.lg-bundle-widget.minimized {{
    width: 60px;
    height: 60px;
}}

.lg-widget-header {{
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 16px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    cursor: pointer;
    user-select: none;
}}

.lg-widget-title {{
    font-size: 18px;
    font-weight: bold;
}}

.lg-widget-toggle {{
    background: none;
    border: none;
    color: white;
    font-size: 24px;
    cursor: pointer;
    padding: 0;
    width: 30px;
    height: 30px;
}}

.lg-widget-content {{
    max-height: 450px;
    overflow-y: auto;
    padding: 16px;
    background: #fafafa;
}}

.lg-widget-info {{
    padding: 12px 16px;
    background: #f0f0f0;
    border-bottom: 1px solid #e0e0e0;
    text-align: center;
    font-size: 13px;
    color: #666;
}}

.lg-widget-info strong {{
    color: #A50034;
    font-weight: 600;
}}

.lg-widget-content::-webkit-scrollbar {{
    width: 6px;
}}

.lg-widget-content::-webkit-scrollbar-thumb {{
    background: #A50034;
    border-radius: 3px;
}}

.lg-bundle-item {{
    display: flex;
    gap: 12px;
    padding: 12px;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    margin-bottom: 12px;
    cursor: pointer;
    transition: all 0.2s;
    background: white;
}}

.lg-bundle-item:hover {{
    border-color: #A50034;
    box-shadow: 0 2px 8px rgba(165,0,52,0.1);
    transform: translateY(-2px);
}}

.lg-bundle-item.selected {{
    border-color: #A50034;
    background: #FFF5F7;
}}

.lg-item-image {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
}}

.lg-item-info {{
    flex: 1;
}}

.lg-item-name {{
    font-weight: 600;
    font-size: 14px;
    margin-bottom: 4px;
    color: #333;
}}

.lg-item-category {{
    color: #666;
    font-size: 12px;
    margin-bottom: 8px;
}}

.lg-item-price {{
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 4px;
    flex-wrap: wrap;
}}

.lg-original-price {{
    text-decoration: line-through;
    color: #999;
    font-size: 13px;
}}

.lg-discount-price {{
    color: #A50034;
    font-weight: bold;
    font-size: 16px;
}}

.lg-discount-badge {{
    background: #A50034;
    color: white;
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: bold;
}}

.lg-checkbox {{
    width: 20px;
    height: 20px;
    border: 2px solid #A50034;
    border-radius: 4px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    transition: all 0.2s;
}}

.lg-checkbox.checked {{
    background: #A50034;
}}

.lg-checkbox.checked::after {{
    content: '✓';
    color: white;
    font-size: 14px;
    font-weight: bold;
}}

.lg-widget-actions {{
    padding: 16px;
    border-top: 1px solid #e0e0e0;
    background: white;
}}

.lg-add-to-cart-btn {{
    width: 100%;
    background: #A50034;
    color: white;
    border: none;
    padding: 14px;
    border-radius: 8px;
    font-size: 16px;
    font-weight: bold;
    cursor: pointer;
    transition: all 0.2s;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}}

.lg-add-to-cart-btn:hover {{
    background: #8B0028;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(165,0,52,0.3);
}}

.lg-add-to-cart-btn:disabled {{
    background: #ccc;
    cursor: not-allowed;
}}

/* ATC Widget (Cart Screenshot 위에 표시) */
.lg-atc-widget {{
    position: fixed !important;
    top: 80px !important;
    right: 20px !important;
    width: 400px;
    max-height: 600px;
    background: #FFF5F7;
    border: 3px solid #A50034;
    border-radius: 12px;
    padding: 20px;
    z-index: 9999999999 !important;
    box-shadow: 0 8px 24px rgba(165,0,52,0.25);
    overflow-y: auto;
    font-family: 'LG Smart UI', Arial, sans-serif;
    display: none;
}}

.lg-atc-widget.active {{
    display: block;
}}

.lg-atc-header {{
    font-size: 22px;
    font-weight: bold;
    color: #A50034;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 10px;
    border-bottom: 2px solid #A50034;
    padding-bottom: 10px;
}}

.lg-atc-item {{
    display: flex;
    gap: 15px;
    padding: 15px;
    background: white;
    border-radius: 8px;
    margin-bottom: 12px;
    border: 2px solid #e0e0e0;
    transition: all 0.2s;
}}

.lg-atc-item:hover {{
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    transform: translateY(-2px);
}}

.lg-atc-image {{
    width: 80px;
    height: 80px;
    object-fit: contain;
    border-radius: 4px;
    border: 1px solid #e0e0e0;
}}

.lg-atc-info {{
    flex: 1;
}}

.lg-atc-name {{
    font-weight: 600;
    margin-bottom: 6px;
    color: #333;
    font-size: 15px;
}}

.lg-atc-category {{
    color: #666;
    font-size: 13px;
    margin-bottom: 8px;
}}

.lg-atc-price {{
    color: #A50034;
    font-weight: bold;
    font-size: 17px;
    margin-bottom: 4px;
}}

.lg-atc-original {{
    text-decoration: line-through;
    color: #999;
    font-size: 14px;
    margin-right: 8px;
}}

.lg-atc-badge {{
    background: linear-gradient(135deg, #A50034 0%, #8B0028 100%);
    color: white;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    display: inline-block;
    margin-top: 6px;
    font-weight: 600;
}}

@media (max-width: 768px) {{
    .lg-bundle-widget, .lg-atc-widget {{
        width: 90vw !important;
        max-width: 400px;
        right: 5vw !important;
    }}
}}
</style>

<!-- Cart Screenshot Overlay -->
<div class="lg-cart-overlay" id="lgCartOverlay">
    <img src="{screenshot_filename}" style="width: 100%; height: auto; display: block;">
</div>

<!-- PDP Bundle Widget -->
<div class="lg-bundle-widget" id="lgBundleWidget">
    <div class="lg-widget-header" onclick="LGBundle.toggleWidget()">
        <div class="lg-widget-title">🎁 Bundle Offers</div>
        <button class="lg-widget-toggle" id="lgToggleBtn">−</button>
    </div>
    
    <div class="lg-widget-info">
        💥 <strong>Special Bundle Discount</strong>
    </div>
    
    <div class="lg-widget-content" id="lgWidgetContent">
        <div id="lgBundleList"></div>
    </div>
    
    <div class="lg-widget-actions">
        <button class="lg-add-to-cart-btn" onclick="LGBundle.showCartWithBundle()">
            Add Bundle to Cart
        </button>
    </div>
</div>

<!-- ATC Widget (Cart Screenshot 위에 표시) -->
<div class="lg-atc-widget" id="lgATCWidget">
    <div class="lg-atc-header">
        🎁 Your Bundle Selection
    </div>
    <div id="lgATCContent"></div>
</div>

<script>
const LGBundle = (function() {{
    const bundleProducts = {bundle_json};
    
    let selectedProducts = bundleProducts.filter(p => p.isSelected).map(p => p.id);
    let isMinimized = false;
    
    function init() {{
        renderBundleList();
        interceptOriginalAddToCart();
    }}
    
    function interceptOriginalAddToCart() {{
        // 페이지 로드 완료 대기
        setTimeout(() => {{
            // 원본 페이지의 모든 "Add to Cart" 버튼 감지
            const realButtons = document.querySelectorAll(
                'button[class*="MuiLoadingButton"], ' +
                'button[class*="MuiButton"], ' +
                'button[data-track-click*="add-to-cart"], ' +
                'button.add-to-cart, ' +
                'button[aria-label*="Add to Cart"], ' +
                'button[type="button"]'
            );
            
            console.log(`🔍 Found ${{realButtons.length}} potential Add to Cart buttons`);
            
            realButtons.forEach((btn, index) => {{
                const buttonText = btn.textContent.trim().toLowerCase();
                
                // "Add to Cart" 텍스트가 포함된 버튼만 감지
                if (buttonText.includes('add to cart')) {{
                    console.log(`✅ Attaching listener to button ${{index}}: ${{btn.textContent.trim()}}`);
                    
                    // 클릭 이벤트 가로채기
                    btn.addEventListener('click', function(e) {{
                        console.log('🎯 Add to Cart clicked - intercepting!');
                        
                        // 원본 동작 완전히 차단
                        e.preventDefault();
                        e.stopPropagation();
                        e.stopImmediatePropagation();
                        
                        // Cart Screenshot + ATC Widget 표시
                        showCartOverlay();
                        
                        return false;
                    }}, {{ capture: true, passive: false }});
                }}
            }});
        }}, 2000); // 2초 후 실행 (페이지 완전 로드 대기)
    }}
    
    function showCartOverlay() {{
        console.log('🎬 showCartOverlay called - Base product only');
        document.getElementById('lgCartOverlay').classList.add('active');
        document.getElementById('lgATCWidget').classList.add('active');
        
        // ATC Widget에 안내 메시지만 표시 (Base 제품 제외)
        renderATCWidget(false);
    }}
    
    function showCartWithBundle() {{
        console.log('🎬 showCartWithBundle called - Bundle products only');
        document.getElementById('lgCartOverlay').classList.add('active');
        document.getElementById('lgATCWidget').classList.add('active');
        
        // ATC Widget에 Bundle products만 표시
        renderATCWidget(true);
    }}
    
    function renderATCWidget(includeBundle) {{
        const container = document.getElementById('lgATCContent');
        if (!container) return;
        
        let html = '';
        
        if (includeBundle) {{
            // 위젯 버튼 클릭: Bundle products만
            const selectedItems = bundleProducts.filter(p => selectedProducts.includes(p.id));
            
            if (selectedItems.length === 0) {{
                html = `
                    <div style="text-align: center; padding: 40px 20px; color: #999;">
                        <p style="font-size: 16px; font-weight: 600; margin-bottom: 10px;">No bundle products selected</p>
                        <p style="font-size: 14px;">Select products from the bundle widget below</p>
                    </div>
                `;
            }} else {{
                selectedItems.forEach(product => {{
                    const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
                    html += `
                        <div class="lg-atc-item">
                            <img src="${{product.imageUrl}}" alt="${{product.name}}" class="lg-atc-image">
                            <div class="lg-atc-info">
                                <div class="lg-atc-name">${{product.name}}</div>
                                <div class="lg-atc-category">${{product.category}}</div>
                                <div>
                                    <span class="lg-atc-original">${{product.originalPrice.toFixed(2)}}</span>
                                    <span class="lg-atc-price">${{discountedPrice.toFixed(2)}}</span>
                                </div>
                                <span class="lg-atc-badge">✓ Bundle: ${{product.discountPercent.toFixed(1)}}% OFF</span>
                            </div>
                        </div>
                    `;
                }});
            }}
        }} else {{
            // 원본 Add to Cart 클릭: 안내 메시지만 (Base 제품 없음)
            html = `
                <div style="text-align: center; padding: 60px 30px;">
                    <div style="font-size: 64px; margin-bottom: 20px;">✓</div>
                    <p style="font-size: 20px; font-weight: 700; color: #A50034; margin-bottom: 15px;">
                        Product Added to Cart!
                    </p>
                    <p style="font-size: 15px; color: #666; line-height: 1.6;">
                        💡 Don't forget to check our<br>
                        <strong style="color: #A50034;">Special Bundle Offers</strong> below!
                    </p>
                </div>
            `;
        }}
        
        container.innerHTML = html;
        console.log('✅ ATC Widget rendered, includeBundle:', includeBundle);
    }}
    
    function renderBundleList() {{
        const container = document.getElementById('lgBundleList');
        if (!container) return;
        
        container.innerHTML = bundleProducts.map(product => {{
            const isSelected = selectedProducts.includes(product.id);
            const discountedPrice = product.originalPrice * (1 - product.discountPercent / 100);
            
            return `
                <div class="lg-bundle-item ${{isSelected ? 'selected' : ''}}" onclick="LGBundle.toggleProduct('${{product.id}}')">
                    <div class="lg-checkbox ${{isSelected ? 'checked' : ''}}"></div>
                    <img src="${{product.imageUrl}}" alt="${{product.name}}" class="lg-item-image">
                    <div class="lg-item-info">
                        <div class="lg-item-name">${{product.name}}</div>
                        <div class="lg-item-category">${{product.category}}</div>
                        <div class="lg-item-price">
                            <span class="lg-original-price">${{product.originalPrice.toFixed(2)}}</span>
                            <span class="lg-discount-price">${{discountedPrice.toFixed(2)}}</span>
                            <span class="lg-discount-badge">${{product.discountPercent.toFixed(1)}}% OFF</span>
                        </div>
                    </div>
                </div>
            `;
        }}).join('');
    }}
    
    function toggleProduct(productId) {{
        const index = selectedProducts.indexOf(productId);
        if (index > -1) {{
            selectedProducts.splice(index, 1);
        }} else {{
            selectedProducts.push(productId);
        }}
        renderBundleList();
    }}
    
    function toggleWidget() {{
        const widget = document.getElementById('lgBundleWidget');
        const toggleBtn = document.getElementById('lgToggleBtn');
        const content = document.getElementById('lgWidgetContent');
        const actions = document.querySelector('.lg-widget-actions');
        const info = document.querySelector('.lg-widget-info');
        
        isMinimized = !isMinimized;
        
        if (isMinimized) {{
            widget.classList.add('minimized');
            toggleBtn.textContent = '+';
            content.style.display = 'none';
            actions.style.display = 'none';
            info.style.display = 'none';
        }} else {{
            widget.classList.remove('minimized');
            toggleBtn.textContent = '−';
            content.style.display = 'block';
            actions.style.display = 'block';
            info.style.display = 'block';
        }}
    }}
    
    if (document.readyState === 'loading') {{
        document.addEventListener('DOMContentLoaded', init);
    }} else {{
        init();
    }}
    
    return {{ toggleProduct, toggleWidget, showCartWithBundle }};
}})();
</script>
'''
    
    return widget_html

# -----------------------------------------------------------------------------
# Section 16: Widget Generation UI and Selenium Automation Integration
# -----------------------------------------------------------------------------
# Purpose: Allow users to download PDP/ATC pages and insert widgets via button clicks
# Modification Guide:
#   - Button layout: Adjust columns ratio
#   - Progress state: Customize progress_bar, spinner
#   - File save path: Change save_dir
# -----------------------------------------------------------------------------

def insert_widget_to_html_fast(html_content, widget_html):
    """
    Fast widget insertion (using regex)
    
    Args:
        html_content: Original HTML string
        widget_html: Widget HTML string to insert
    
    Returns:
        HTML string with widget inserted
    """
    # Find </body> and insert right before it
    if '</body>' in html_content:
        return html_content.replace('</body>', f'{widget_html}\n</body>', 1)
    else:
        return html_content + '\n' + widget_html

# Widget generation section
st.markdown("---")
st.markdown("<br>", unsafe_allow_html=True)

st.markdown("<h2 style='font-size: 2.2rem; font-weight: bold; color: #2C3E50;'>✨ Generate Widget for Website ✨</h2>", unsafe_allow_html=True)

# Check if base product and recommendations are selected
if 'selected_products_from_chart' in st.session_state and len(st.session_state.selected_products_from_chart) > 0:
    
    if 'selected_base_model' in locals():
        pdp_url = get_base_product_pdp_url(selected_base_model)
        
        if pdp_url:
            # Display info
            st.markdown(f"""
**Base Model:** {selected_base_model.upper()}  
**PDP URL:** [{pdp_url}]({pdp_url})
            """)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # ⭐ Initialize session state for generated content
            if 'pdp_content' not in st.session_state:
                st.session_state['pdp_content'] = None
                st.session_state['pdp_filename'] = None
                st.session_state['cart_content'] = None
                st.session_state['cart_filename'] = None
            
            # Single generate button
            if st.button("🎯 Generate PDP & Cart Pages", type="primary", use_container_width=False, key="generate_widget_button"):
                
                with st.spinner("📄 Generating pages with widgets..."):
                    
                    try:
                        import time
                        import requests
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Step 1: Generate PDP widget
                        status_text.text("1/6 Generating PDP widget...")
                        progress_bar.progress(17)
                        pdp_widget = generate_pdp_widget_html()
                        
                        # Step 2: Download PDP page
                        status_text.text("2/6 Downloading PDP page...")
                        progress_bar.progress(33)
                        response = requests.get(pdp_url, timeout=30)
                        pdp_html = response.text
                        
                        # Step 3: Insert widget into PDP
                        status_text.text("3/6 Inserting widget into PDP...")
                        progress_bar.progress(50)
                        pdp_with_widget = insert_widget_to_html_fast(pdp_html, pdp_widget)
                        
                        # Save PDP
                        pdp_filename = f"{selected_base_model}_PDP_with_widget.html"
                        pdp_path = Path('webclone') / pdp_filename
                        pdp_path.parent.mkdir(exist_ok=True)
                        with open(pdp_path, 'w', encoding='utf-8') as f:
                            f.write(pdp_with_widget)
                        
                        # Step 4: Generate ATC widget
                        status_text.text("4/6 Generating Cart widget...")
                        progress_bar.progress(67)
                        atc_widget = generate_atc_widget_html()
                        
                        # Step 5: Download Cart page
                        status_text.text("5/6 Downloading Cart page...")
                        progress_bar.progress(83)
                        cart_response = requests.get('https://www.lg.com/us/checkout/cart', timeout=30)
                        cart_html = cart_response.text
                        
                        # Step 6: Insert widget into Cart
                        status_text.text("6/6 Inserting widget into Cart...")
                        progress_bar.progress(100)
                        cart_with_widget = insert_widget_to_html_fast(cart_html, atc_widget)
                        
                        # Save Cart
                        cart_filename = f"{selected_base_model}_Cart_with_widget.html"
                        cart_path = Path('webclone') / cart_filename
                        with open(cart_path, 'w', encoding='utf-8') as f:
                            f.write(cart_with_widget)
                        
                        time.sleep(0.5)
                        progress_bar.empty()
                        status_text.empty()
                        
                        # ⭐ Store in session state
                        st.session_state['pdp_content'] = pdp_with_widget
                        st.session_state['pdp_filename'] = pdp_filename
                        st.session_state['cart_content'] = cart_with_widget
                        st.session_state['cart_filename'] = cart_filename
                        
                        # Success message
                        st.success("✅ Successfully generated both pages with widgets!")
                        
                        # ⭐ Force rerun to show download buttons
                        st.rerun()
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        import traceback
                        with st.expander("🔍 Error Details"):
                            st.code(traceback.format_exc())
            
            # ⭐ Show download buttons if files are generated
            if st.session_state.get('pdp_content') and st.session_state.get('cart_content'):
                st.markdown("<br>", unsafe_allow_html=True)
                
                st.success("✅ Pages generated successfully!")
                
                # Download buttons
                dl_col1, dl_col2 = st.columns(2)
                
                with dl_col1:
                    st.download_button(
                        label="📥 Download PDP Page",
                        data=st.session_state['pdp_content'],
                        file_name=st.session_state['pdp_filename'],
                        mime='text/html',
                        use_container_width=True,
                        key="download_pdp_btn"
                    )
                
                with dl_col2:
                    st.download_button(
                        label="📥 Download Cart Page",
                        data=st.session_state['cart_content'],
                        file_name=st.session_state['cart_filename'],
                        mime='text/html',
                        use_container_width=True,
                        key="download_cart_btn"
                    )
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # File info
                st.info(f"""
**Generated Files:**
- PDP: `{st.session_state['pdp_filename']}`
- Cart: `{st.session_state['cart_filename']}`
- Location: `webclone/` folder
                """)
        else:
            st.warning(f"⚠️ PDP URL not found for {selected_base_model}")
            st.info("💡 Please check model_image_us.csv file")
    else:
        st.warning("⚠️ Please select a base product first")
else:
    st.warning("⚠️ Please select recommended products first")
