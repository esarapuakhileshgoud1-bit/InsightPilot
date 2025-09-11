"""
AI-Powered Business Insights Dashboard
=====================================
A comprehensive Streamlit application for business data analysis with AI-generated insights.

Features:
- CSV file upload and data preview
- Automatic data cleaning and preprocessing
- Business metrics calculation
- Interactive visualizations
- AI-powered business recommendations
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import json
import os
import re
import hashlib
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from openai import OpenAI

# =============================================================================
# CONFIGURATION AND SETUP
# =============================================================================

# Page configuration
st.set_page_config(
    page_title="AI Business Insights Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# OpenAI setup - using the newest OpenAI model is "gpt-5" which was released August 7, 2025.
# do not change this unless explicitly requested by the user
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)
else:
    openai_client = None

# =============================================================================
# DATA SCHEMA AND INFERENCE CLASSES
# =============================================================================

@dataclass
class ColumnInfo:
    """Information about a single column."""
    name: str
    dtype: str
    semantic_role: Optional[str] = None
    confidence: float = 0.0
    unique_count: int = 0
    null_count: int = 0
    sample_values: Optional[List[str]] = None

@dataclass
class DataSchema:
    """Complete schema information for a dataset."""
    columns: Dict[str, ColumnInfo]
    total_rows: int
    file_hash: str
    suggested_mappings: Optional[Dict[str, Optional[str]]] = None

# =============================================================================
# DATA PREPROCESSING AND INFERENCE FUNCTIONS
# =============================================================================

def preprocess_numeric_column(series: pd.Series) -> pd.Series:
    """
    Clean and convert a series to numeric, handling currency symbols, commas, percentages, and negatives.
    
    Args:
        series: Pandas series to clean
        
    Returns:
        Cleaned numeric series
    """
    if series.dtype in ['int64', 'float64']:
        return series
    
    # Convert to string and clean
    cleaned = series.astype(str)
    
    # Handle parentheses as negatives (accounting format)
    is_negative = cleaned.str.contains(r'\(.*\)', regex=True, na=False)
    
    # Handle percentages (convert to decimal)
    is_percentage = cleaned.str.contains('%', na=False)
    
    # Remove currency symbols, commas, parentheses
    cleaned = cleaned.str.replace(r'[$€£¥₹,()]', '', regex=True)
    
    # Remove percentage sign for now
    cleaned = cleaned.str.replace('%', '', regex=True)
    
    # Remove any remaining non-numeric characters except dots and minus signs
    cleaned = cleaned.str.replace(r'[^\d.-]', '', regex=True)
    
    # Convert to numeric
    numeric_series = pd.to_numeric(cleaned, errors='coerce')
    
    # Apply percentage conversion (divide by 100)
    numeric_series = np.where(is_percentage, numeric_series / 100, numeric_series)
    
    # Apply negative sign for parenthetical values
    numeric_series = np.where(is_negative, -numeric_series, numeric_series)
    
    return pd.Series(numeric_series, index=series.index)

def detect_semantic_role(column_name: str, series: pd.Series) -> Tuple[str, float]:
    """
    Detect the semantic role of a column based on name and data characteristics.
    
    Args:
        column_name: Name of the column
        series: Pandas series data
        
    Returns:
        Tuple of (role, confidence_score)
    """
    name_lower = column_name.lower()
    
    # Define semantic patterns with confidence scores
    patterns = {
        'revenue': {
            'keywords': ['revenue', 'sales', 'amount', 'price', 'cost', 'total', 'value', 'payment'],
            'base_confidence': 0.8
        },
        'quantity': {
            'keywords': ['quantity', 'qty', 'units', 'count', 'number', 'volume'],
            'base_confidence': 0.7
        },
        'date': {
            'keywords': ['date', 'time', 'day', 'month', 'year', 'created', 'updated', 'order_date'],
            'base_confidence': 0.9
        },
        'customer': {
            'keywords': ['customer', 'client', 'user', 'account', 'buyer', 'name'],
            'base_confidence': 0.7
        },
        'location': {
            'keywords': ['region', 'country', 'state', 'city', 'location', 'area', 'zone', 'territory'],
            'base_confidence': 0.8
        },
        'product': {
            'keywords': ['product', 'item', 'sku', 'category', 'type', 'model'],
            'base_confidence': 0.7
        },
        'id': {
            'keywords': ['id', 'identifier', 'key', 'code', 'number'],
            'base_confidence': 0.6
        }
    }
    
    best_role = 'unknown'
    best_confidence = 0.0
    
    for role, config in patterns.items():
        confidence = 0.0
        
        # Check for keyword matches
        for keyword in config['keywords']:
            if keyword in name_lower:
                confidence = config['base_confidence']
                # Boost confidence for exact matches
                if keyword == name_lower:
                    confidence += 0.1
                break
        
        # Additional checks based on data characteristics
        if role == 'revenue' and confidence > 0:
            # Boost if numeric and has reasonable range
            numeric_series = preprocess_numeric_column(series)
            if not numeric_series.isna().all() and numeric_series.max() > numeric_series.min():
                confidence += 0.1
        
        elif role == 'date' and confidence > 0:
            # Try to parse as datetime
            try:
                pd.to_datetime(series.dropna().head(100), errors='raise', infer_datetime_format=True)
                confidence += 0.2
            except:
                confidence *= 0.3
        
        elif role == 'id':
            # High uniqueness suggests ID
            uniqueness = series.nunique() / len(series) if len(series) > 0 else 0
            if uniqueness > 0.8:
                confidence = max(confidence, 0.7)
        
        elif role in ['customer', 'location', 'product']:
            # Moderate uniqueness suggests categorical
            uniqueness = series.nunique() / len(series) if len(series) > 0 else 0
            if 0.1 < uniqueness < 0.8:
                confidence += 0.1
        
        if confidence > best_confidence:
            best_confidence = confidence
            best_role = role
    
    return best_role, best_confidence

@st.cache_data
def infer_schema(df: pd.DataFrame, file_hash: str) -> DataSchema:
    """
    Infer the schema of a dataframe with semantic role detection.
    
    Args:
        df: DataFrame to analyze
        file_hash: Hash of the file for caching
        
    Returns:
        DataSchema object with column information
    """
    columns_info = {}
    
    for col in df.columns:
        series = df[col]
        
        # Basic statistics
        unique_count = int(series.nunique())
        null_count = int(series.isnull().sum())
        sample_values = series.dropna().astype(str).head(5).tolist()
        
        # Determine data type
        if series.dtype in ['int64', 'float64']:
            dtype = 'numeric'
        elif pd.api.types.is_datetime64_any_dtype(series):
            dtype = 'datetime'
        else:
            # Try to infer if it's actually numeric or datetime
            numeric_converted = preprocess_numeric_column(series)
            if not numeric_converted.isna().all():
                dtype = 'numeric'
            else:
                try:
                    pd.to_datetime(series.dropna().head(100), errors='raise')
                    dtype = 'datetime'
                except:
                    dtype = 'categorical' if unique_count < len(df) * 0.5 else 'text'
        
        # Detect semantic role
        semantic_role, confidence = detect_semantic_role(col, series)
        
        columns_info[col] = ColumnInfo(
            name=col,
            dtype=dtype,
            semantic_role=semantic_role,
            confidence=confidence,
            unique_count=unique_count,
            null_count=null_count,
            sample_values=sample_values
        )
    
    # Generate suggested mappings
    suggested_mappings = generate_suggested_mappings(columns_info)
    
    return DataSchema(
        columns=columns_info,
        total_rows=len(df),
        file_hash=file_hash,
        suggested_mappings=suggested_mappings
    )

def generate_suggested_mappings(columns_info: Dict[str, ColumnInfo]) -> Dict[str, Optional[str]]:
    """
    Generate suggested column mappings based on semantic roles and confidence.
    
    Args:
        columns_info: Dictionary of column information
        
    Returns:
        Dictionary of suggested mappings
    """
    mappings: Dict[str, Optional[str]] = {
        'primary_measure': None,
        'primary_dimension': None,
        'date_column': None,
        'id_column': None
    }
    
    # Find best candidates for each role
    revenue_candidates = [(col, info) for col, info in columns_info.items() 
                         if info.semantic_role == 'revenue' and info.dtype == 'numeric']
    
    location_candidates = [(col, info) for col, info in columns_info.items() 
                          if info.semantic_role == 'location' and info.dtype == 'categorical']
    
    date_candidates = [(col, info) for col, info in columns_info.items() 
                      if info.semantic_role == 'date']
    
    id_candidates = [(col, info) for col, info in columns_info.items() 
                    if info.semantic_role == 'id']
    
    # Select best candidates
    if revenue_candidates:
        mappings['primary_measure'] = max(revenue_candidates, key=lambda x: x[1].confidence)[0]
    else:
        # Fallback to any numeric column
        numeric_cols = [col for col, info in columns_info.items() if info.dtype == 'numeric']
        if numeric_cols:
            mappings['primary_measure'] = numeric_cols[0]
    
    if location_candidates:
        mappings['primary_dimension'] = max(location_candidates, key=lambda x: x[1].confidence)[0]
    else:
        # Fallback to any categorical column
        categorical_cols = [col for col, info in columns_info.items() if info.dtype == 'categorical']
        if categorical_cols:
            mappings['primary_dimension'] = categorical_cols[0]
    
    if date_candidates:
        mappings['date_column'] = max(date_candidates, key=lambda x: x[1].confidence)[0]
    
    if id_candidates:
        mappings['id_column'] = max(id_candidates, key=lambda x: x[1].confidence)[0]
    
    return mappings

# =============================================================================
# COLUMN MAPPING UI FUNCTIONS
# =============================================================================

def render_column_mapping_ui(schema: DataSchema) -> Dict[str, Optional[str]]:
    """
    Render the column mapping UI in the sidebar.
    
    Args:
        schema: DataSchema object with column information
        
    Returns:
        Dictionary of user-selected column mappings
    """
    st.sidebar.header("🎯 Column Mapping")
    
    # Initialize session state for mappings if not exists
    if 'column_mappings' not in st.session_state or st.session_state.get('file_hash') != schema.file_hash:
        st.session_state.column_mappings = schema.suggested_mappings or {}
        st.session_state.file_hash = schema.file_hash
    
    # Display schema information
    with st.sidebar.expander("📋 Detected Schema", expanded=False):
        for col_name, col_info in schema.columns.items():
            confidence_emoji = "🟢" if col_info.confidence > 0.7 else "🟡" if col_info.confidence > 0.4 else "🔴"
            st.write(f"**{col_name}**")
            st.write(f"  {confidence_emoji} Type: {col_info.dtype}")
            if col_info.semantic_role and col_info.semantic_role != 'unknown':
                st.write(f"  🎯 Role: {col_info.semantic_role} ({col_info.confidence:.2f})")
            st.write(f"  📊 Unique: {col_info.unique_count}, Nulls: {col_info.null_count}")
    
    mappings = st.session_state.column_mappings.copy()
    
    # Column selection widgets
    st.sidebar.subheader("💰 Primary Measure (Revenue/Sales)")
    numeric_cols = ['None'] + [col for col, info in schema.columns.items() if info.dtype == 'numeric']
    current_measure = mappings.get('primary_measure', 'None')
    if current_measure not in numeric_cols:
        current_measure = 'None'
    
    measure_index = numeric_cols.index(current_measure) if current_measure and current_measure in numeric_cols else 0
    mappings['primary_measure'] = st.sidebar.selectbox(
        "Select revenue/sales column:",
        numeric_cols,
        index=measure_index,
        help="This column will be used for calculating total sales, average order value, etc."
    )
    if mappings['primary_measure'] == 'None':
        mappings['primary_measure'] = None
    
    st.sidebar.subheader("🌍 Primary Dimension (Region/Category)")
    categorical_cols = ['None'] + [col for col, info in schema.columns.items() if info.dtype in ['categorical', 'text']]
    current_dimension = mappings.get('primary_dimension', 'None')
    if current_dimension not in categorical_cols:
        current_dimension = 'None'
    
    dimension_index = categorical_cols.index(current_dimension) if current_dimension and current_dimension in categorical_cols else 0
    mappings['primary_dimension'] = st.sidebar.selectbox(
        "Select grouping column:",
        categorical_cols,
        index=dimension_index,
        help="This column will be used for grouping data in charts (e.g., by region, category, etc.)"
    )
    if mappings['primary_dimension'] == 'None':
        mappings['primary_dimension'] = None
    
    st.sidebar.subheader("📅 Date Column (Optional)")
    # Only include columns that are datetime or can be successfully parsed as dates
    valid_date_cols = []
    for col, info in schema.columns.items():
        if info.dtype == 'datetime':
            valid_date_cols.append(col)
        elif info.semantic_role == 'date' and info.confidence > 0.5:
            # Only include text columns that were detected as dates with good confidence
            valid_date_cols.append(col)
    
    date_cols = ['None'] + valid_date_cols
    current_date = mappings.get('date_column', 'None')
    if current_date not in date_cols:
        current_date = 'None'
    
    date_index = date_cols.index(current_date) if current_date and current_date in date_cols else 0
    mappings['date_column'] = st.sidebar.selectbox(
        "Select date column:",
        date_cols,
        index=date_index,
        help="Optional: Select a date column for time-based analysis"
    )
    if mappings['date_column'] == 'None':
        mappings['date_column'] = None
    
    st.sidebar.subheader("🆔 ID Column (Optional)")
    all_cols = ['None'] + list(schema.columns.keys())
    current_id = mappings.get('id_column', 'None')
    if current_id not in all_cols:
        current_id = 'None'
    
    id_index = all_cols.index(current_id) if current_id and current_id in all_cols else 0
    mappings['id_column'] = st.sidebar.selectbox(
        "Select ID column:",
        all_cols,
        index=id_index,
        help="Optional: Select an ID column for counting unique orders/transactions"
    )
    if mappings['id_column'] == 'None':
        mappings['id_column'] = None
    
    # Reset button
    if st.sidebar.button("🔄 Reset to Suggested Mappings"):
        st.session_state.column_mappings = schema.suggested_mappings or {}
        st.rerun()
    
    # Update session state
    st.session_state.column_mappings = mappings
    
    return mappings

def calculate_flexible_metrics(df: pd.DataFrame, mappings: Dict[str, Optional[str]], schema: DataSchema) -> Dict[str, Any]:
    """
    Calculate business metrics based on flexible column mappings.
    
    Args:
        df: Cleaned pandas DataFrame
        mappings: User-selected column mappings
        schema: DataSchema object
        
    Returns:
        Dictionary containing calculated metrics
    """
    metrics: Dict[str, Any] = {'mappings_used': mappings}
    
    try:
        # Basic metrics always available
        metrics['total_rows'] = len(df)
        metrics['total_columns'] = len(df.columns)
        
        # Measure-based metrics
        measure_col = mappings.get('primary_measure')
        if measure_col and measure_col in df.columns:
            # Always ensure numeric conversion for measure columns
            measure_series = preprocess_numeric_column(df[measure_col])
            # Only proceed if we have valid numeric data
            if not measure_series.isna().all():
                
                metrics['total_sales'] = float(measure_series.sum())
                metrics['average_order_value'] = float(measure_series.mean())
                metrics['median_order_value'] = float(measure_series.median())
                metrics['max_order_value'] = float(measure_series.max())
                metrics['min_order_value'] = float(measure_series.min())
                metrics['measure_column'] = measure_col
        
        # ID-based metrics
        id_col = mappings.get('id_column')
        if id_col and id_col in df.columns:
            unique_orders = df[id_col].nunique()
            metrics['unique_orders'] = unique_orders
            
            if measure_col and 'total_sales' in metrics:
                metrics['aov_by_id'] = metrics['total_sales'] / unique_orders if unique_orders > 0 else 0
        
        # Dimension-based metrics
        dimension_col = mappings.get('primary_dimension')
        if dimension_col and dimension_col in df.columns:
            metrics['unique_categories'] = df[dimension_col].nunique()
            metrics['dimension_column'] = dimension_col
            
            if measure_col and measure_col in df.columns:
                # Top categories by measure - ensure numeric conversion
                df_temp = df.copy()
                df_temp[measure_col] = preprocess_numeric_column(df_temp[measure_col])
                category_totals = df_temp.groupby(dimension_col)[measure_col].sum().sort_values(ascending=False)
                metrics['top_categories'] = category_totals.head(10).to_dict()
        
        # Date-based metrics
        date_col = mappings.get('date_column')
        if date_col and date_col in df.columns:
            try:
                df_with_date = df.copy()
                df_with_date[date_col] = pd.to_datetime(df_with_date[date_col], errors='coerce')
                date_range = df_with_date[date_col].dropna()
                
                if len(date_range) > 0:
                    metrics['date_range'] = {
                        'start': date_range.min().strftime('%Y-%m-%d'),
                        'end': date_range.max().strftime('%Y-%m-%d'),
                        'days': (date_range.max() - date_range.min()).days
                    }
                    metrics['date_column'] = date_col
            except:
                pass
        
    except Exception as e:
        metrics['error'] = str(e)
    
    return metrics

# =============================================================================
# HELPER FUNCTIONS
# ============================================================================="

@st.cache_data
def load_and_clean_data(uploaded_file):
    """
    Load CSV data, perform automatic cleaning, and infer schema.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        tuple: (cleaned_dataframe, cleaning_report, schema)
    """
    try:
        # Generate file hash for caching
        file_content = uploaded_file.getvalue()
        file_hash = hashlib.md5(file_content).hexdigest()
        
        # Load the CSV file with flexible parsing
        df = pd.read_csv(uploaded_file, encoding='utf-8')
        
        # Create a copy for cleaning
        df_cleaned = df.copy()
        
        # Initialize cleaning report
        cleaning_report = {
            "original_rows": len(df),
            "original_columns": len(df.columns),
            "duplicates_removed": 0,
            "missing_values_filled": 0,
            "columns_processed": list(df.columns)
        }
        
        # Remove duplicates
        initial_rows = len(df_cleaned)
        df_cleaned = df_cleaned.drop_duplicates()
        cleaning_report["duplicates_removed"] = initial_rows - len(df_cleaned)
        
        # Preprocess and clean columns based on inferred types
        missing_count = df_cleaned.isnull().sum().sum()
        
        # First pass: infer schema to understand column types
        temp_schema = infer_schema(df_cleaned.head(1000), file_hash)  # Use sample for initial inference
        
        # Clean columns based on inferred types
        for col_name, col_info in temp_schema.columns.items():
            if col_info.dtype == 'numeric':
                # Clean and convert numeric columns
                cleaned_series = preprocess_numeric_column(df_cleaned[col_name])
                df_cleaned[col_name] = cleaned_series.fillna(cleaned_series.median())
            
            elif col_info.dtype == 'datetime':
                # Convert to datetime
                try:
                    df_cleaned[col_name] = pd.to_datetime(df_cleaned[col_name], errors='coerce')
                except:
                    pass
            
            elif col_info.dtype in ['categorical', 'text']:
                # Fill missing categorical values
                if df_cleaned[col_name].isnull().sum() > 0:
                    mode_values = df_cleaned[col_name].mode()
                    if len(mode_values) > 0:
                        df_cleaned[col_name] = df_cleaned[col_name].fillna(mode_values.iloc[0])
                    else:
                        df_cleaned[col_name] = df_cleaned[col_name].fillna('Unknown')
        
        cleaning_report["missing_values_filled"] = missing_count
        cleaning_report["final_rows"] = len(df_cleaned)
        
        # Generate final schema
        schema = infer_schema(df_cleaned, file_hash)
        
        return df_cleaned, cleaning_report, schema
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None, None

@st.cache_data



def create_dynamic_visualizations(df: pd.DataFrame, mappings: Dict[str, Optional[str]], schema: DataSchema) -> bool:
    """
    Create dynamic visualizations based on mapped columns.
    
    Args:
        df: DataFrame to visualize
        mappings: User-selected column mappings
        schema: DataSchema object
        
    Returns:
        bool: True if charts were created, False otherwise
    """
    charts_created = False
    
    measure_col = mappings.get('primary_measure')
    dimension_col = mappings.get('primary_dimension')
    date_col = mappings.get('date_column')
    
    # Chart 1: Measure by Dimension (e.g., Sales by Region)
    if measure_col and dimension_col and measure_col in df.columns and dimension_col in df.columns:
        try:
            # Ensure measure column is numeric
            measure_series = preprocess_numeric_column(df[measure_col])
            df_chart = df.copy()
            df_chart[measure_col] = measure_series
            
            # Group by dimension and sum measure
            chart_data = df_chart.groupby(dimension_col)[measure_col].sum().reset_index()
            chart_data = chart_data.sort_values(measure_col, ascending=False).head(15)  # Top 15
            
            fig = px.bar(
                chart_data,
                x=dimension_col,
                y=measure_col,
                title=f"Total {measure_col} by {dimension_col}",
                labels={measure_col: f"Total {measure_col}", dimension_col: dimension_col},
                color=measure_col,
                color_continuous_scale="Blues"
            )
            
            fig.update_layout(
                showlegend=False,
                height=500,
                xaxis_title=dimension_col,
                yaxis_title=f"Total {measure_col}"
            )
            
            # Format y-axis for currency if it looks like money
            if any(keyword in measure_col.lower() for keyword in ['revenue', 'sales', 'amount', 'price', 'cost']):
                fig.update_layout(yaxis_tickformat='$,.0f')
            
            st.plotly_chart(fig, width='stretch')
            charts_created = True
            
        except Exception as e:
            st.warning(f"Could not create {measure_col} by {dimension_col} chart: {str(e)}")
    
    # Chart 2: Time series if date column is available
    if date_col and measure_col and date_col in df.columns and measure_col in df.columns:
        try:
            df_time = df.copy()
            df_time[date_col] = pd.to_datetime(df_time[date_col], errors='coerce')
            df_time = df_time.dropna(subset=[date_col])
            
            if len(df_time) > 0:
                # Ensure measure column is numeric
                measure_series = preprocess_numeric_column(df_time[measure_col])
                df_time[measure_col] = measure_series
                
                # Resample by day/week/month based on data range
                df_time = df_time.set_index(date_col)
                date_range_days = (df_time.index.max() - df_time.index.min()).days
                
                if date_range_days > 365:
                    freq = 'M'  # Monthly
                    title_freq = "Monthly"
                elif date_range_days > 30:
                    freq = 'W'  # Weekly
                    title_freq = "Weekly"
                else:
                    freq = 'D'  # Daily
                    title_freq = "Daily"
                
                time_data = df_time[measure_col].resample(freq).sum().reset_index()
                
                fig = px.line(
                    time_data,
                    x=date_col,
                    y=measure_col,
                    title=f"{title_freq} {measure_col} Over Time",
                    labels={measure_col: f"Total {measure_col}", date_col: "Date"}
                )
                
                fig.update_layout(height=400)
                
                if any(keyword in measure_col.lower() for keyword in ['revenue', 'sales', 'amount', 'price', 'cost']):
                    fig.update_layout(yaxis_tickformat='$,.0f')
                
                st.plotly_chart(fig, width='stretch')
                charts_created = True
                
        except Exception as e:
            st.warning(f"Could not create time series chart: {str(e)}")
    
    # Chart 3: Distribution of measure
    if measure_col and measure_col in df.columns:
        try:
            measure_series = preprocess_numeric_column(df[measure_col])
            
            fig = px.histogram(
                x=measure_series,
                title=f"Distribution of {measure_col}",
                labels={'x': measure_col, 'y': 'Count'}
            )
            
            fig.update_layout(height=400)
            
            if any(keyword in measure_col.lower() for keyword in ['revenue', 'sales', 'amount', 'price', 'cost']):
                fig.update_layout(xaxis_tickformat='$,.0f')
            
            st.plotly_chart(fig, width='stretch')
            charts_created = True
            
        except Exception as e:
            st.warning(f"Could not create distribution chart: {str(e)}")
    
    return charts_created

def generate_flexible_ai_insights(df: pd.DataFrame, mappings: Dict[str, Optional[str]], metrics: Dict[str, Any], schema: DataSchema) -> Dict[str, Any]:
    """
    Generate AI-powered insights using flexible column mappings.
    
    Args:
        df: DataFrame to analyze
        mappings: User-selected column mappings
        metrics: Calculated metrics
        schema: DataSchema object
        
    Returns:
        Dictionary containing AI insights
    """
    if not openai_client:
        return {
            "error": "OpenAI API key not configured. Please add your OPENAI_API_KEY to the environment variables.",
            "recommendations": []
        }
    
    try:
        # Prepare data summary for AI analysis
        data_summary = {
            "total_rows": len(df),
            "columns": list(df.columns),
            "column_mappings": mappings,
            "detected_schema": {col: {"type": info.dtype, "role": info.semantic_role, "confidence": info.confidence} 
                             for col, info in schema.columns.items()},
            "calculated_metrics": {k: v for k, v in metrics.items() if k != 'mappings_used'}
        }
        
        # Add specific analysis based on mappings
        measure_col = mappings.get('primary_measure')
        dimension_col = mappings.get('primary_dimension')
        
        if measure_col and measure_col in df.columns:
            measure_stats = {
                'column_name': measure_col,
                'total': float(df[measure_col].sum()) if pd.api.types.is_numeric_dtype(df[measure_col]) else "N/A",
                'average': float(df[measure_col].mean()) if pd.api.types.is_numeric_dtype(df[measure_col]) else "N/A",
                'distribution': df[measure_col].describe().to_dict() if pd.api.types.is_numeric_dtype(df[measure_col]) else "N/A"
            }
            data_summary['primary_measure_analysis'] = measure_stats
        
        if dimension_col and dimension_col in df.columns:
            top_categories = df[dimension_col].value_counts().head(10).to_dict()
            data_summary['dimension_analysis'] = {
                'column_name': dimension_col,
                'unique_categories': df[dimension_col].nunique(),
                'top_categories': top_categories
            }
        
        # Create prompt for AI analysis
        prompt = f"""
        As a business analytics expert, analyze this flexible business dataset and provide actionable insights:

        Data Overview:
        {json.dumps(data_summary, indent=2, default=str)}

        The user has mapped their columns as follows:
        - Primary Measure (Revenue/Sales): {measure_col or 'Not mapped'}
        - Primary Dimension (Category/Region): {dimension_col or 'Not mapped'}
        - Date Column: {mappings.get('date_column') or 'Not mapped'}
        - ID Column: {mappings.get('id_column') or 'Not mapped'}

        Please provide:
        1. 3-5 key business insights based on the mapped data and detected patterns
        2. 3-5 specific actionable recommendations considering the data structure
        3. Potential areas of concern or data quality issues
        4. Strategic suggestions for business growth based on available metrics
        5. Suggestions for additional data that would be valuable to collect

        Focus your analysis on the columns the user has mapped as most important.

        Format your response as JSON with the following structure:
        {{
            "key_insights": ["insight1", "insight2", "insight3"],
            "recommendations": ["recommendation1", "recommendation2", "recommendation3"],
            "concerns": ["concern1", "concern2"],
            "opportunities": ["opportunity1", "opportunity2"],
            "data_suggestions": ["suggestion1", "suggestion2"],
            "summary": "Overall assessment of the business performance and data quality"
        }}
        """
        
        # Generate AI insights using gpt-5
        response = openai_client.chat.completions.create(
            model="gpt-5",  # the newest OpenAI model is "gpt-5" which was released August 7, 2025.
            messages=[
                {"role": "system", "content": "You are a senior business analyst with expertise in data-driven insights and strategic recommendations for flexible business datasets."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            max_tokens=1500
        )
        
        # Parse the AI response
        response_content = response.choices[0].message.content
        if response_content:
            ai_insights = json.loads(response_content)
            return ai_insights
        else:
            return {
                "error": "No response from AI",
                "recommendations": ["Unable to generate insights at this time."]
            }
        
    except Exception as e:
        return {
            "error": f"Error generating AI insights: {str(e)}",
            "recommendations": ["Unable to generate AI insights at this time."]
        }

def generate_ai_insights(df, metrics):
    """
    Generate AI-powered business insights using OpenAI API.
    
    Args:
        df: Cleaned pandas DataFrame
        metrics: Dictionary of calculated business metrics
        
    Returns:
        dict: AI-generated insights and recommendations
    """
    if not openai_client:
        return {
            "error": "OpenAI API key not configured. Please add your OPENAI_API_KEY to the environment variables.",
            "recommendations": []
        }
    
    try:
        # Prepare data summary for AI analysis
        data_summary = {
            "total_rows": len(df),
            "columns": list(df.columns),
            "metrics": metrics
        }
        
        # Add regional analysis if available
        region_cols = [col for col in df.columns if 'region' in col.lower()]
        if region_cols and metrics.get('revenue_column'):
            region_col = region_cols[0]
            revenue_col = metrics['revenue_column']
            region_performance = df.groupby(region_col)[revenue_col].agg(['sum', 'mean', 'count']).to_dict()
            data_summary['regional_performance'] = region_performance
        
        # Create prompt for AI analysis
        prompt = f"""
        As a business analytics expert, analyze this business data and provide actionable insights:

        Data Summary:
        {json.dumps(data_summary, indent=2, default=str)}

        Please provide:
        1. 3-5 key business insights based on the data
        2. 3-5 specific actionable recommendations
        3. Potential areas of concern or opportunity
        4. Strategic suggestions for business growth

        Format your response as JSON with the following structure:
        {{
            "key_insights": ["insight1", "insight2", "insight3"],
            "recommendations": ["recommendation1", "recommendation2", "recommendation3"],
            "concerns": ["concern1", "concern2"],
            "opportunities": ["opportunity1", "opportunity2"],
            "summary": "Overall assessment of the business performance"
        }}
        """
        
        # Generate AI insights using gpt-5
        response = openai_client.chat.completions.create(
            model="gpt-5",  # the newest OpenAI model is "gpt-5" which was released August 7, 2025.
            messages=[
                {"role": "system", "content": "You are a senior business analyst with expertise in data-driven insights and strategic recommendations."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            max_tokens=1500
        )
        
        # Parse the AI response
        response_content = response.choices[0].message.content
        if response_content:
            ai_insights = json.loads(response_content)
            return ai_insights
        else:
            return {
                "error": "No response from AI",
                "recommendations": ["Unable to generate insights at this time."]
            }
        
    except Exception as e:
        return {
            "error": f"Error generating AI insights: {str(e)}",
            "recommendations": ["Unable to generate AI insights at this time."]
        }

# =============================================================================
# STREAMLIT APPLICATION LAYOUT
# =============================================================================

def main():
    """
    Main Streamlit application function.
    """
    
    # App header
    st.title("🚀 AI-Powered Business Insights Dashboard")
    st.markdown("---")
    st.markdown("""
    **Upload your business data and get instant AI-powered insights!**
    
    This dashboard automatically cleans your data, calculates key metrics, and provides AI-generated recommendations to help grow your business.
    """)
    
    # Sidebar for file upload and configuration
    with st.sidebar:
        st.header("📁 Data Upload")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv",
            help="Upload a CSV file with your business data. Expected columns: OrderID, Customer, Region, Revenue"
        )
        
        # Instructions  
        st.markdown("### 📋 Flexible Data Format")
        st.markdown("""
        Upload **any CSV file** with your business data! The dashboard will:
        - 🔍 **Automatically detect** column types and purposes
        - 🎯 **Suggest mappings** for common business columns
        - 🛠️ **Let you customize** which columns to use for analysis
        - 📊 **Generate charts** and insights based on your data
        
        **Supported column types:**
        - 💰 Numeric (revenue, sales, amounts, quantities)
        - 🏷️ Categorical (regions, products, categories)
        - 📅 Dates (order dates, timestamps)
        - 🆔 Identifiers (order IDs, customer IDs)
        """)
        
        # API key status
        st.markdown("### 🔑 API Configuration")
        if OPENAI_API_KEY:
            st.success("✅ OpenAI API key configured")
        else:
            st.warning("⚠️ OpenAI API key not found")
            st.markdown("Add OPENAI_API_KEY to environment variables for AI insights.")
    
    # Main content area
    if uploaded_file is not None:
        # Load and clean the data
        with st.spinner("🔄 Loading and cleaning data..."):
            df_cleaned, cleaning_report, schema = load_and_clean_data(uploaded_file)
        
        if df_cleaned is not None and schema is not None:
            # =================================================================
            # COLUMN MAPPING UI
            # =================================================================
            mappings = render_column_mapping_ui(schema)
            
            # =================================================================
            # SECTION 1: RAW DATA OVERVIEW
            # =================================================================
            st.header("📊 Raw Data Overview")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Data Preview")
                st.dataframe(df_cleaned.head(10), width='stretch')
                
                # Download cleaned data option
                csv_data = df_cleaned.to_csv(index=False)
                st.download_button(
                    label="📥 Download Cleaned Data",
                    data=csv_data,
                    file_name="cleaned_business_data.csv",
                    mime="text/csv"
                )
            
            with col2:
                st.subheader("Data Quality Report")
                if cleaning_report:
                    st.metric("Total Rows", cleaning_report["final_rows"])
                    st.metric("Total Columns", cleaning_report["original_columns"])
                    st.metric("Duplicates Removed", cleaning_report["duplicates_removed"])
                    st.metric("Missing Values Filled", cleaning_report["missing_values_filled"])
                else:
                    st.error("Could not generate data quality report")
            
            # =================================================================
            # SECTION 2: BUSINESS METRICS
            # =================================================================
            st.header("📈 Business Metrics")
            
            # Calculate flexible metrics based on user mappings
            metrics = calculate_flexible_metrics(df_cleaned, mappings, schema)
            
            if 'error' not in metrics:
                # Dynamic metrics display based on available data
                metric_cols = []
                if 'total_sales' in metrics:
                    metric_cols.append(("💰 Total Sales", f"${metrics['total_sales']:,.2f}"))
                if 'average_order_value' in metrics:
                    metric_cols.append(("📊 Average Order Value", f"${metrics['average_order_value']:.2f}"))
                if 'total_rows' in metrics:
                    metric_cols.append(("🛒 Total Records", f"{metrics['total_rows']:,}"))
                if 'unique_orders' in metrics:
                    metric_cols.append(("📋 Unique Orders", f"{metrics['unique_orders']:,}"))
                if 'unique_categories' in metrics:
                    metric_cols.append(("🏷️ Categories", f"{metrics['unique_categories']:,}"))
                
                # Display metrics in columns
                if metric_cols:
                    cols = st.columns(min(len(metric_cols), 4))
                    for i, (label, value) in enumerate(metric_cols[:4]):
                        with cols[i]:
                            st.metric(label, value)
                    
                    # Display additional metrics if more than 4
                    if len(metric_cols) > 4:
                        cols = st.columns(min(len(metric_cols) - 4, 4))
                        for i, (label, value) in enumerate(metric_cols[4:8]):
                            with cols[i]:
                                st.metric(label, value)
                
                # Display mapping information
                with st.expander("📊 Current Column Mappings", expanded=False):
                    mapping_info = []
                    if mappings.get('primary_measure'):
                        mapping_info.append(f"💰 **Revenue Column:** {mappings['primary_measure']}")
                    if mappings.get('primary_dimension'):
                        mapping_info.append(f"🌍 **Grouping Column:** {mappings['primary_dimension']}")
                    if mappings.get('date_column'):
                        mapping_info.append(f"📅 **Date Column:** {mappings['date_column']}")
                    if mappings.get('id_column'):
                        mapping_info.append(f"🆔 **ID Column:** {mappings['id_column']}")
                    
                    if mapping_info:
                        for info in mapping_info:
                            st.markdown(info)
                    else:
                        st.info("No columns mapped yet. Use the sidebar to map your columns.")
            else:
                st.error(f"Error calculating metrics: {metrics['error']}")
            
            # =================================================================
            # SECTION 3: DYNAMIC VISUALIZATIONS
            # =================================================================
            st.header("📊 Interactive Charts")
            
            # Create dynamic visualizations based on mapped columns
            charts_created = create_dynamic_visualizations(df_cleaned, mappings, schema)
            
            if not charts_created:
                st.info("💡 **Map columns in the sidebar to generate charts automatically!**")
                
                # Fallback: Show basic data exploration
                st.subheader("📊 Basic Data Exploration")
                
                # Show column distribution options
                col_options = list(df_cleaned.columns)
                if col_options:
                    selected_col = st.selectbox("Select a column to explore:", col_options)
                    
                    col_info = schema.columns[selected_col]
                    if col_info.dtype == 'numeric':
                        fig = px.histogram(df_cleaned, x=selected_col, title=f"Distribution of {selected_col}")
                        st.plotly_chart(fig, width='stretch')
                    elif col_info.dtype in ['categorical', 'text']:
                        value_counts = df_cleaned[selected_col].value_counts().head(20)
                        fig = px.bar(x=value_counts.index, y=value_counts.values, 
                                   title=f"Top Values in {selected_col}")
                        fig.update_xaxes(title=selected_col)
                        fig.update_yaxes(title="Count")
                        st.plotly_chart(fig, width='stretch')
            
            # =================================================================
            # SECTION 4: AI-POWERED INSIGHTS
            # =================================================================
            st.header("🧠 AI-Powered Business Insights")
            
            # Show insights button only if we have meaningful mappings
            can_generate_insights = mappings.get('primary_measure') or mappings.get('primary_dimension')
            
            if can_generate_insights:
                if st.button("🚀 Generate AI Insights", type="primary"):
                    with st.spinner("🤖 AI is analyzing your business data..."):
                        ai_insights = generate_flexible_ai_insights(df_cleaned, mappings, metrics, schema)
                    
                    if 'error' in ai_insights:
                        st.error(ai_insights['error'])
                    else:
                        # Display AI insights in organized sections
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("🔍 Key Business Insights")
                            key_insights = ai_insights.get('key_insights', [])
                            if key_insights:
                                for i, insight in enumerate(key_insights, 1):
                                    st.markdown(f"**{i}.** {insight}")
                            else:
                                st.info("No key insights available.")
                            
                            st.subheader("⚠️ Areas of Concern")
                            concerns = ai_insights.get('concerns', [])
                            if concerns:
                                for i, concern in enumerate(concerns, 1):
                                    st.markdown(f"**{i}.** {concern}")
                            else:
                                st.info("No specific concerns identified.")
                        
                        with col2:
                            st.subheader("💡 Actionable Recommendations")
                            recommendations = ai_insights.get('recommendations', [])
                            if recommendations:
                                for i, rec in enumerate(recommendations, 1):
                                    st.markdown(f"**{i}.** {rec}")
                            else:
                                st.info("No recommendations available.")
                            
                            st.subheader("🚀 Growth Opportunities")
                            opportunities = ai_insights.get('opportunities', [])
                            if opportunities:
                                for i, opp in enumerate(opportunities, 1):
                                    st.markdown(f"**{i}.** {opp}")
                            else:
                                st.info("No growth opportunities identified.")
                        
                        # Overall summary
                        if 'summary' in ai_insights:
                            st.subheader("📋 Executive Summary")
                            st.info(ai_insights['summary'])
                        
            else:
                st.info("💡 **Map at least a revenue column or grouping column in the sidebar to enable AI insights.**")
                
                if 'error' in ai_insights:
                    st.error(ai_insights['error'])
                else:
                    # Display AI insights in organized sections
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("🔍 Key Business Insights")
                        key_insights = ai_insights.get('key_insights', [])
                        if key_insights:
                            for i, insight in enumerate(key_insights, 1):
                                st.markdown(f"**{i}.** {insight}")
                        else:
                            st.info("No key insights available.")
                        
                        st.subheader("⚠️ Areas of Concern")
                        concerns = ai_insights.get('concerns', [])
                        if concerns:
                            for i, concern in enumerate(concerns, 1):
                                st.markdown(f"**{i}.** {concern}")
                        else:
                            st.info("No specific concerns identified.")
                    
                    with col2:
                        st.subheader("💡 Actionable Recommendations")
                        recommendations = ai_insights.get('recommendations', [])
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                st.markdown(f"**{i}.** {rec}")
                        else:
                            st.info("No recommendations available.")
                        
                        st.subheader("🚀 Growth Opportunities")
                        opportunities = ai_insights.get('opportunities', [])
                        if opportunities:
                            for i, opp in enumerate(opportunities, 1):
                                st.markdown(f"**{i}.** {opp}")
                        else:
                            st.info("No growth opportunities identified.")
                    
                    # Overall summary
                    if 'summary' in ai_insights:
                        st.subheader("📋 Executive Summary")
                        st.info(ai_insights['summary'])
            
            # =================================================================
            # SECTION 5: ADDITIONAL FEATURES (Scalability Section)
            # =================================================================
            st.header("🔧 Additional Analysis Tools")
            
            with st.expander("📊 Advanced Data Exploration"):
                st.subheader("Column Statistics")
                st.dataframe(df_cleaned.describe(), width='stretch')
                
                st.subheader("Data Types")
                data_types_df = pd.DataFrame({
                    'Column': df_cleaned.columns,
                    'Data Type': df_cleaned.dtypes,
                    'Non-Null Count': df_cleaned.count(),
                    'Null Count': df_cleaned.isnull().sum()
                })
                st.dataframe(data_types_df, width='stretch')
    
    else:
        # Welcome message when no file is uploaded
        st.info("👈 Please upload a CSV file using the sidebar to get started!")
        
        # Sample data format
        st.subheader("📋 Sample Data Format")
        sample_data = pd.DataFrame({
            'OrderID': ['ORD001', 'ORD002', 'ORD003', 'ORD004'],
            'Customer': ['John Doe', 'Jane Smith', 'Bob Johnson', 'Alice Brown'],
            'Region': ['North', 'South', 'East', 'West'],
            'Revenue': [1500.00, 2300.50, 1800.75, 2100.25]
        })
        st.dataframe(sample_data, width='stretch')
        
        # Feature highlights
        st.subheader("✨ Dashboard Features")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **🔧 Data Processing:**
            - Automatic data cleaning
            - Duplicate removal
            - Missing value handling
            - Data quality reporting
            """)
            
            st.markdown("""
            **📊 Visualizations:**
            - Interactive sales charts
            - Regional performance analysis
            - Data distribution plots
            - Customizable views
            """)
        
        with col2:
            st.markdown("""
            **📈 Business Metrics:**
            - Total sales calculation
            - Average order value
            - Order count tracking
            - Statistical summaries
            """)
            
            st.markdown("""
            **🧠 AI Insights:**
            - Automated analysis
            - Actionable recommendations
            - Business opportunities
            - Performance insights
            """)

# =============================================================================
# APPLICATION ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()