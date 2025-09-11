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
# HELPER FUNCTIONS
# =============================================================================

@st.cache_data
def load_and_clean_data(uploaded_file):
    """
    Load CSV data and perform automatic cleaning operations.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        
    Returns:
        tuple: (cleaned_dataframe, cleaning_report)
    """
    try:
        # Load the CSV file
        df = pd.read_csv(uploaded_file)
        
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
        
        # Handle missing values
        missing_count = df_cleaned.isnull().sum().sum()
        
        # Fill missing numeric values with median
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_cleaned[col].isnull().sum() > 0:
                median_val = df_cleaned[col].median()
                df_cleaned[col] = df_cleaned[col].fillna(median_val)
        
        # Fill missing categorical values with mode or 'Unknown'
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if df_cleaned[col].isnull().sum() > 0:
                mode_values = df_cleaned[col].mode()
                if len(mode_values) > 0:
                    df_cleaned[col] = df_cleaned[col].fillna(mode_values.iloc[0])
                else:
                    df_cleaned[col] = df_cleaned[col].fillna('Unknown')
        
        cleaning_report["missing_values_filled"] = missing_count
        cleaning_report["final_rows"] = len(df_cleaned)
        
        return df_cleaned, cleaning_report
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None, None

def calculate_business_metrics(df):
    """
    Calculate key business metrics from the dataset.
    
    Args:
        df: Cleaned pandas DataFrame
        
    Returns:
        dict: Dictionary containing calculated metrics
    """
    metrics = {}
    
    try:
        # Detect revenue column (case-insensitive)
        revenue_cols = [col for col in df.columns if 'revenue' in col.lower() or 'sales' in col.lower() or 'amount' in col.lower()]
        
        if revenue_cols:
            revenue_col = revenue_cols[0]
            df[revenue_col] = pd.to_numeric(df[revenue_col], errors='coerce')
            
            # Calculate metrics
            metrics['total_sales'] = df[revenue_col].sum()
            metrics['average_order_value'] = df[revenue_col].mean()
            metrics['total_orders'] = len(df)
            metrics['revenue_column'] = revenue_col
            
            # Additional metrics
            metrics['median_order_value'] = df[revenue_col].median()
            metrics['max_order_value'] = df[revenue_col].max()
            metrics['min_order_value'] = df[revenue_col].min()
            
        else:
            # Fallback metrics if no revenue column found
            metrics['total_orders'] = len(df)
            metrics['revenue_column'] = None
            
    except Exception as e:
        st.error(f"Error calculating metrics: {str(e)}")
        metrics['error'] = str(e)
    
    return metrics

def create_sales_by_region_chart(df):
    """
    Create an interactive bar chart showing sales by region.
    
    Args:
        df: Cleaned pandas DataFrame
        
    Returns:
        plotly figure object
    """
    try:
        # Detect region and revenue columns
        region_cols = [col for col in df.columns if 'region' in col.lower() or 'location' in col.lower() or 'area' in col.lower()]
        revenue_cols = [col for col in df.columns if 'revenue' in col.lower() or 'sales' in col.lower() or 'amount' in col.lower()]
        
        if not region_cols:
            return None, "No region column found in the data"
            
        if not revenue_cols:
            return None, "No revenue column found in the data"
            
        region_col = region_cols[0]
        revenue_col = revenue_cols[0]
        
        # Convert revenue to numeric
        df[revenue_col] = pd.to_numeric(df[revenue_col], errors='coerce')
        
        # Group by region and calculate total sales
        region_sales = df.groupby(region_col)[revenue_col].sum().reset_index()
        region_sales = region_sales.sort_values(revenue_col, ascending=False)
        
        # Create the bar chart
        fig = px.bar(
            region_sales,
            x=region_col,
            y=revenue_col,
            title=f"Total Sales by {region_col}",
            labels={revenue_col: "Total Sales ($)", region_col: region_col},
            color=revenue_col,
            color_continuous_scale="Blues"
        )
        
        # Customize the chart
        fig.update_layout(
            showlegend=False,
            height=500,
            xaxis_title=region_col,
            yaxis_title="Total Sales ($)"
        )
        
        # Format y-axis to show currency
        fig.update_layout(yaxis_tickformat='$,.0f')
        
        return fig, None
        
    except Exception as e:
        return None, f"Error creating chart: {str(e)}"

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
        st.markdown("### 📋 Expected Data Format")
        st.markdown("""
        Your CSV should contain columns like:
        - **OrderID** (unique identifier)
        - **Customer** (customer name/ID)
        - **Region** (geographical region)
        - **Revenue/Sales** (monetary amount)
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
            df_cleaned, cleaning_report = load_and_clean_data(uploaded_file)
        
        if df_cleaned is not None:
            # =================================================================
            # SECTION 1: RAW DATA OVERVIEW
            # =================================================================
            st.header("📊 Raw Data Overview")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Data Preview")
                st.dataframe(df_cleaned.head(10), use_container_width=True)
                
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
            
            # Calculate metrics
            metrics = calculate_business_metrics(df_cleaned)
            
            if 'error' not in metrics:
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    if 'total_sales' in metrics:
                        st.metric(
                            "💰 Total Sales",
                            f"${metrics['total_sales']:,.2f}"
                        )
                    
                with col2:
                    if 'average_order_value' in metrics:
                        st.metric(
                            "📊 Average Order Value",
                            f"${metrics['average_order_value']:.2f}"
                        )
                
                with col3:
                    st.metric(
                        "🛒 Total Orders",
                        f"{metrics['total_orders']:,}"
                    )
                
                with col4:
                    if 'median_order_value' in metrics:
                        st.metric(
                            "📊 Median Order Value",
                            f"${metrics['median_order_value']:.2f}"
                        )
            
            # =================================================================
            # SECTION 3: VISUALIZATIONS
            # =================================================================
            st.header("📊 Interactive Charts")
            
            # Sales by Region Chart
            chart_fig, chart_error = create_sales_by_region_chart(df_cleaned)
            
            if chart_fig:
                st.plotly_chart(chart_fig, use_container_width=True)
            else:
                st.warning(f"⚠️ Could not create regional sales chart: {chart_error}")
                
                # Alternative visualization - show data distribution
                st.subheader("📊 Data Distribution")
                numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    selected_col = st.selectbox("Select column to visualize:", numeric_cols)
                    fig = px.histogram(df_cleaned, x=selected_col, title=f"Distribution of {selected_col}")
                    st.plotly_chart(fig, use_container_width=True)
            
            # =================================================================
            # SECTION 4: AI-POWERED INSIGHTS
            # =================================================================
            st.header("🧠 AI-Powered Business Insights")
            
            if st.button("🚀 Generate AI Insights", type="primary"):
                with st.spinner("🤖 AI is analyzing your business data..."):
                    ai_insights = generate_ai_insights(df_cleaned, metrics)
                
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
                st.dataframe(df_cleaned.describe(), use_container_width=True)
                
                st.subheader("Data Types")
                data_types_df = pd.DataFrame({
                    'Column': df_cleaned.columns,
                    'Data Type': df_cleaned.dtypes,
                    'Non-Null Count': df_cleaned.count(),
                    'Null Count': df_cleaned.isnull().sum()
                })
                st.dataframe(data_types_df, use_container_width=True)
    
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
        st.dataframe(sample_data, use_container_width=True)
        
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