"""
Comprehensive Streamlit Dashboard for Ethiopia Financial Inclusion Forecasting
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import DataLoader
from preprocessing import DataPreprocessor
from event_impact import EventImpactModeler
from forecasting import FinancialInclusionForecaster

# Page configuration
st.set_page_config(
    page_title="Ethiopia Financial Inclusion Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .insight-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load all datasets"""
    loader = DataLoader(data_dir="data/raw")
    df, impact_links, ref_codes = loader.load_all()
    obs = loader.get_observations(df)
    events = loader.get_events(df)
    targets = loader.get_targets(df)
    return df, impact_links, obs, events, targets

@st.cache_data
def generate_forecasts(obs, events, impact_links):
    """Generate forecasts for key indicators"""
    modeler = EventImpactModeler()
    forecaster = FinancialInclusionForecaster()
    
    forecast_years = [2025, 2026, 2027]
    indicators = ['ACC_OWNERSHIP', 'USG_DIGITAL_PAYMENT', 'ACC_MM_ACCOUNT']
    
    forecasts = {}
    for indicator in indicators:
        fc = forecaster.forecast_indicator(
            obs, indicator, forecast_years,
            events_df=events,
            impact_links=impact_links,
            event_impact_modeler=modeler,
            include_events=True
        )
        forecasts[indicator] = fc
    
    return forecasts

def main():
    """Main dashboard function"""
    
    # Load data
    try:
        df, impact_links, obs, events, targets = load_data()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return
    
    # Sidebar navigation
    st.sidebar.title("📊 Navigation")
    page = st.sidebar.radio(
        "Select Page",
        ["Overview", "Trends Analysis", "Event Impact", "Forecasts", "Inclusion Projections"]
    )
    
    # Page routing
    if page == "Overview":
        show_overview(obs, events)
    elif page == "Trends Analysis":
        show_trends(obs, events)
    elif page == "Event Impact":
        show_event_impact(events, impact_links, obs)
    elif page == "Forecasts":
        show_forecasts(obs, events, impact_links)
    elif page == "Inclusion Projections":
        show_projections(obs, events, impact_links, targets)

def show_overview(obs, events):
    """Overview page with key metrics"""
    st.markdown('<p class="main-header">Ethiopia Financial Inclusion Overview</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Business Context
    Ethiopia is undergoing rapid digital financial transformation. This dashboard tracks progress on two core dimensions 
    of financial inclusion as defined by the World Bank's Global Findex:
    - **Access** — Account Ownership Rate
    - **Usage** — Digital Payment Adoption Rate
    """)
    
    # Key metrics
    st.subheader("📈 Current State (2024)")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Account Ownership
    acc_own_2024 = obs[(obs['indicator_code'] == 'ACC_OWNERSHIP') & 
                       (obs['observation_date'].dt.year == 2024)]['value_numeric'].values
    if len(acc_own_2024) > 0:
        col1.metric("Account Ownership", f"{acc_own_2024[0]:.1f}%", "↑ 3pp since 2021")
    
    # Mobile Money
    mm_2024 = obs[(obs['indicator_code'] == 'ACC_MM_ACCOUNT') & 
                  (obs['observation_date'].dt.year == 2024)]['value_numeric'].values
    if len(mm_2024) > 0:
        col2.metric("Mobile Money Penetration", f"{mm_2024[0]:.1f}%", "↑ 4.75pp since 2021")
    
    # Digital Payments
    dig_pay_2024 = obs[(obs['indicator_code'] == 'USG_DIGITAL_PAYMENT') & 
                       (obs['observation_date'].dt.year == 2024)]['value_numeric'].values
    if len(dig_pay_2024) > 0:
        col3.metric("Digital Payment Usage", f"{dig_pay_2024[0]:.1f}%", "Growing")
    
    # Gender Gap
    male_2024 = obs[(obs['indicator_code'] == 'ACC_OWNERSHIP_MALE') & 
                    (obs['observation_date'].dt.year == 2024)]['value_numeric'].values
    female_2024 = obs[(obs['indicator_code'] == 'ACC_OWNERSHIP_FEMALE') & 
                      (obs['observation_date'].dt.year == 2024)]['value_numeric'].values
    if len(male_2024) > 0 and len(female_2024) > 0:
        gap = male_2024[0] - female_2024[0]
        col4.metric("Gender Gap", f"{gap:.1f}pp", "Needs attention")
    
    # Market highlights
    st.subheader("🎯 Market Highlights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h4>Telebirr</h4>
        <p><strong>54M+</strong> users since 2021 launch</p>
        <p>First major mobile money platform</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
        <h4>Digital P2P vs ATM</h4>
        <p><strong>115%</strong> ratio in 2024</p>
        <p>P2P transfers now exceed ATM withdrawals</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h4>M-Pesa</h4>
        <p><strong>10M+</strong> users since 2023 entry</p>
        <p>Second major competitor adding choice</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="metric-card">
        <h4>NFIS-II Target</h4>
        <p><strong>60%</strong> account ownership by 2028</p>
        <p>National Financial Inclusion Strategy</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Event timeline summary
    st.subheader("📅 Recent Key Events")
    
    recent_events = events.sort_values('event_date', ascending=False).head(5)
    for _, event in recent_events.iterrows():
        event_date = event['event_date'].strftime('%b %Y')
        st.markdown(f"- **{event_date}**: {event['notes']} ({event['category']})")

def show_trends(obs, events):
    """Trends analysis page"""
    st.markdown('<p class="main-header">Historical Trends Analysis</p>', unsafe_allow_html=True)
    
    # Date range selector
    st.sidebar.subheader("Filters")
    min_year = int(obs['observation_date'].min().year)
    max_year = int(obs['observation_date'].max().year)
    year_range = st.sidebar.slider("Year Range", min_year, max_year, (min_year, max_year))
    
    # Filter data
    mask = (obs['observation_date'].dt.year >= year_range[0]) & (obs['observation_date'].dt.year <= year_range[1])
    filtered_obs = obs[mask]
    
    # Account Ownership Trajectory
    st.subheader("📊 Account Ownership Trajectory")
    
    acc_own = filtered_obs[filtered_obs['indicator_code'] == 'ACC_OWNERSHIP'].sort_values('observation_date')
    
    if not acc_own.empty:
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=acc_own['observation_date'],
            y=acc_own['value_numeric'],
            mode='lines+markers',
            name='Account Ownership',
            line=dict(color='#1f77b4', width=3),
            marker=dict(size=10)
        ))
        
        # Add event markers
        for _, event in events.iterrows():
            if year_range[0] <= event['event_date'].year <= year_range[1]:
                fig.add_vline(
                    x=event['event_date'],
                    line_dash="dash",
                    line_color="red",
                    opacity=0.5,
                    annotation_text=event['notes'][:20],
                    annotation_position="top"
                )
        
        fig.update_layout(
            title="Account Ownership Over Time with Key Events",
            xaxis_title="Year",
            yaxis_title="% of Adults",
            height=500,
            hovermode='x unified'
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Comparison: Account Ownership vs Mobile Money
    st.subheader("📱 Account Ownership vs Mobile Money Accounts")
    
    acc_own = filtered_obs[filtered_obs['indicator_code'] == 'ACC_OWNERSHIP'].sort_values('observation_date')
    mm_acc = filtered_obs[filtered_obs['indicator_code'] == 'ACC_MM_ACCOUNT'].sort_values('observation_date')
    
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    if not acc_own.empty:
        fig.add_trace(
            go.Scatter(x=acc_own['observation_date'], y=acc_own['value_numeric'],
                      name='Account Ownership', mode='lines+markers',
                      line=dict(color='#1f77b4', width=2)),
            secondary_y=False
        )
    
    if not mm_acc.empty:
        fig.add_trace(
            go.Scatter(x=mm_acc['observation_date'], y=mm_acc['value_numeric'],
                      name='Mobile Money', mode='lines+markers',
                      line=dict(color='#2ecc71', width=2)),
            secondary_y=True
        )
    
    fig.update_layout(title="Dual-Axis Comparison", height=500)
    fig.update_xaxes(title_text="Year")
    fig.update_yaxes(title_text="Account Ownership (%)", secondary_y=False)
    fig.update_yaxes(title_text="Mobile Money (%)", secondary_y=True)
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Gender and Geographic Analysis
    st.subheader("🔍 Disaggregated Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Gender gap
        gender_data = filtered_obs[filtered_obs['indicator_code'].isin(['ACC_OWNERSHIP_MALE', 'ACC_OWNERSHIP_FEMALE'])]
        if not gender_data.empty:
            pivot = gender_data.pivot_table(
                values='value_numeric',
                index='observation_date',
                columns='indicator_code'
            )
            
            fig = go.Figure()
            if 'ACC_OWNERSHIP_MALE' in pivot.columns:
                fig.add_trace(go.Bar(x=pivot.index, y=pivot['ACC_OWNERSHIP_MALE'], name='Male'))
            if 'ACC_OWNERSHIP_FEMALE' in pivot.columns:
                fig.add_trace(go.Bar(x=pivot.index, y=pivot['ACC_OWNERSHIP_FEMALE'], name='Female'))
            
            fig.update_layout(title="Gender Gap in Account Ownership", height=400, barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Urban-Rural gap
        geo_data = filtered_obs[filtered_obs['indicator_code'].isin(['ACC_OWNERSHIP_URBAN', 'ACC_OWNERSHIP_RURAL'])]
        if not geo_data.empty:
            pivot = geo_data.pivot_table(
                values='value_numeric',
                index='observation_date',
                columns='indicator_code'
            )
            
            fig = go.Figure()
            if 'ACC_OWNERSHIP_URBAN' in pivot.columns:
                fig.add_trace(go.Bar(x=pivot.index, y=pivot['ACC_OWNERSHIP_URBAN'], name='Urban'))
            if 'ACC_OWNERSHIP_RURAL' in pivot.columns:
                fig.add_trace(go.Bar(x=pivot.index, y=pivot['ACC_OWNERSHIP_RURAL'], name='Rural'))
            
            fig.update_layout(title="Urban-Rural Gap in Account Ownership", height=400, barmode='group')
            st.plotly_chart(fig, use_container_width=True)
    
    # Infrastructure trends
    st.subheader("🏗️ Infrastructure Enablers")
    
    infra_indicators = {
        'INFRA_4G_COVERAGE': '4G Coverage',
        'INFRA_MOBILE_SUBS': 'Mobile Subscriptions',
        'INFRA_POS_DENSITY': 'POS Terminals',
        'INFRA_AGENT_COUNT': 'Agent Networks'
    }
    
    selected_infra = st.multiselect(
        "Select Infrastructure Indicators",
        options=list(infra_indicators.keys()),
        default=['INFRA_4G_COVERAGE', 'INFRA_POS_DENSITY'],
        format_func=lambda x: infra_indicators[x]
    )
    
    if selected_infra:
        fig = go.Figure()
        
        for indicator in selected_infra:
            data = filtered_obs[filtered_obs['indicator_code'] == indicator].sort_values('observation_date')
            if not data.empty:
                fig.add_trace(go.Scatter(
                    x=data['observation_date'],
                    y=data['value_numeric'],
                    mode='lines+markers',
                    name=infra_indicators[indicator]
                ))
        
        fig.update_layout(title="Infrastructure Trends", height=500, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

def show_event_impact(events, impact_links, obs):
    """Event impact modeling page"""
    st.markdown('<p class="main-header">Event Impact Analysis</p>', unsafe_allow_html=True)
    
    st.markdown("""
    This section models how policies, product launches, and infrastructure investments 
    affect financial inclusion indicators.
    """)
    
    # Event-Indicator Matrix
    st.subheader("🔗 Event-Indicator Association Matrix")
    
    modeler = EventImpactModeler()
    indicators = ['ACC_OWNERSHIP', 'ACC_MM_ACCOUNT', 'USG_DIGITAL_PAYMENT']
    
    matrix = modeler.create_event_indicator_matrix(events, impact_links, indicators)
    
    # Heatmap
    fig = go.Figure(data=go.Heatmap(
        z=matrix.values,
        x=matrix.columns,
        y=matrix.index,
        colorscale='RdYlGn',
        zmid=0,
        text=matrix.values,
        texttemplate='%{text:.1f}',
        textfont={"size": 10},
        colorbar=dict(title="Impact (pp)")
    ))
    
    fig.update_layout(
        title="Impact of Events on Indicators (Percentage Points)",
        height=600,
        xaxis_title="Indicators",
        yaxis_title="Events"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed impact summary
    st.subheader("📋 Detailed Impact Relationships")
    
    summary = modeler.create_impact_summary(events, impact_links, indicators)
    
    if not summary.empty:
        # Format for display
        display_df = summary[['event_name', 'event_date', 'indicator', 'impact_magnitude', 
                             'lag_months', 'evidence_basis', 'confidence']].copy()
        display_df['event_date'] = pd.to_datetime(display_df['event_date']).dt.strftime('%Y-%m-%d')
        
        st.dataframe(display_df, use_container_width=True)
        
        # Download button
        csv = display_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Impact Summary",
            data=csv,
            file_name="event_impact_summary.csv",
            mime="text/csv"
        )
    
    # Event details
    st.subheader("🔍 Event Details")
    
    event_names = events['notes'].tolist()
    selected_event = st.selectbox("Select an event to analyze", event_names)
    
    if selected_event:
        event_row = events[events['notes'] == selected_event].iloc[0]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Date", event_row['event_date'].strftime('%B %Y'))
        col2.metric("Category", event_row['category'].replace('_', ' ').title())
        col3.metric("Geography", event_row['geography'])
        
        st.markdown(f"**Description:** {event_row['notes']}")
        st.markdown(f"**Source:** {event_row['source_name']}")
        
        # Show impacts of this event
        event_id = event_row['record_id']
        event_impacts = summary[summary['event_name'] == selected_event]
        
        if not event_impacts.empty:
            st.markdown("**Modeled Impacts:**")
            for _, impact in event_impacts.iterrows():
                st.write(f"- {impact['indicator']}: {impact['impact_magnitude']:.1f}pp "
                        f"({impact['impact_direction']}, {impact['lag_months']} month lag)")

def show_forecasts(obs, events, impact_links):
    """Forecasts page"""
    st.markdown('<p class="main-header">Financial Inclusion Forecasts (2025-2027)</p>', unsafe_allow_html=True)
    
    st.markdown("""
    Forecasts generated using trend models augmented with event impacts.
    """)
    
    # Generate forecasts
    with st.spinner("Generating forecasts..."):
        forecasts = generate_forecasts(obs, events, impact_links)
    
    # Indicator selector
    indicator_map = {
        'ACC_OWNERSHIP': 'Account Ownership (Access)',
        'USG_DIGITAL_PAYMENT': 'Digital Payment Usage',
        'ACC_MM_ACCOUNT': 'Mobile Money Accounts'
    }
    
    selected_indicator = st.selectbox(
        "Select Indicator",
        options=list(indicator_map.keys()),
        format_func=lambda x: indicator_map[x]
    )
    
    if selected_indicator in forecasts:
        fc = forecasts[selected_indicator]
        
        if not fc.empty:
            # Display forecast table
            st.subheader("📊 Forecast Summary")
            
            display_fc = fc[['year', 'base_forecast', 'lower_95ci', 'upper_95ci', 
                            'optimistic', 'pessimistic']].copy()
            display_fc.columns = ['Year', 'Base Forecast', '95% CI Lower', '95% CI Upper', 
                                 'Optimistic', 'Pessimistic']
            
            # Format as percentages
            for col in display_fc.columns[1:]:
                display_fc[col] = display_fc[col].apply(lambda x: f"{x:.1f}%")
            
            st.table(display_fc)
            
            # Visualization
            st.subheader("📈 Forecast Visualization")
            
            # Get historical data
            hist = obs[obs['indicator_code'] == selected_indicator].sort_values('observation_date')
            
            fig = go.Figure()
            
            # Historical
            fig.add_trace(go.Scatter(
                x=hist['observation_date'],
                y=hist['value_numeric'],
                mode='lines+markers',
                name='Historical',
                line=dict(color='black', width=2),
                marker=dict(size=8)
            ))
            
            # Base forecast
            fig.add_trace(go.Scatter(
                x=fc['date'],
                y=fc['base_forecast'],
                mode='lines+markers',
                name='Base Forecast',
                line=dict(color='blue', width=2, dash='dash'),
                marker=dict(size=8)
            ))
            
            # Confidence interval
            fig.add_trace(go.Scatter(
                x=fc['date'].tolist() + fc['date'].tolist()[::-1],
                y=fc['upper_95ci'].tolist() + fc['lower_95ci'].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(0,100,200,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                name='95% Confidence Interval',
                showlegend=True
            ))
            
            # Scenarios
            fig.add_trace(go.Scatter(
                x=fc['date'],
                y=fc['optimistic'],
                mode='lines',
                name='Optimistic',
                line=dict(color='green', width=1.5, dash='dot')
            ))
            
            fig.add_trace(go.Scatter(
                x=fc['date'],
                y=fc['pessimistic'],
                mode='lines',
                name='Pessimistic',
                line=dict(color='red', width=1.5, dash='dot')
            ))
            
            fig.update_layout(
                title=f"{indicator_map[selected_indicator]} - Historical & Forecast",
                xaxis_title="Year",
                yaxis_title="% of Adults",
                height=600,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
            # Model info
            st.subheader("ℹ️ Model Information")
            col1, col2, col3 = st.columns(3)
            col1.metric("Model Type", fc['model_type'].iloc[0].title())
            col2.metric("R² Score", f"{fc['r2_score'].iloc[0]:.3f}")
            col3.metric("Forecast Horizon", "3 years")

def show_projections(obs, events, impact_links, targets):
    """Inclusion projections and policy targets page"""
    st.markdown('<p class="main-header">Financial Inclusion Projections</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### Progress Toward NFIS-II Targets
    
    The National Financial Inclusion Strategy II (2023-2028) sets ambitious targets for Ethiopia.
    """)
    
    # Generate forecasts
    with st.spinner("Generating projections..."):
        forecasts = generate_forecasts(obs, events, impact_links)
    
    # NFIS-II Targets
    st.subheader("🎯 NFIS-II Targets (by 2028)")
    
    col1, col2, col3 = st.columns(3)
    
    target_acc = targets[targets['indicator_code'] == 'ACC_OWNERSHIP']['value_numeric'].values
    if len(target_acc) > 0:
        col1.metric("Account Ownership Target", f"{target_acc[0]:.0f}%")
    
    target_dig = targets[targets['indicator_code'] == 'USG_DIGITAL_PAYMENT']['value_numeric'].values
    if len(target_dig) > 0:
        col2.metric("Digital Payment Target", f"{target_dig[0]:.0f}%")
    
    target_mm = targets[targets['indicator_code'] == 'ACC_MM_ACCOUNT']['value_numeric'].values
    if len(target_mm) > 0:
        col3.metric("Mobile Money Target", f"{target_mm[0]:.0f}%")
    
    # Progress visualization
    st.subheader("📊 Progress Tracking")
    
    # Account Ownership progress
    if 'ACC_OWNERSHIP' in forecasts:
        fc = forecasts['ACC_OWNERSHIP']
        hist = obs[obs['indicator_code'] == 'ACC_OWNERSHIP'].sort_values('observation_date')
        
        fig = go.Figure()
        
        # Historical
        fig.add_trace(go.Scatter(
            x=hist['observation_date'],
            y=hist['value_numeric'],
            mode='lines+markers',
            name='Historical',
            line=dict(color='black', width=2)
        ))
        
        # Forecast
        if not fc.empty:
            fig.add_trace(go.Scatter(
                x=fc['date'],
                y=fc['base_forecast'],
                mode='lines+markers',
                name='Forecast',
                line=dict(color='blue', width=2, dash='dash')
            ))
            
            # Add 2028 target line
            if len(target_acc) > 0:
                fig.add_hline(
                    y=target_acc[0],
                    line_dash="dash",
                    line_color="green",
                    annotation_text="2028 Target: 60%",
                    annotation_position="right"
                )
        
        fig.update_layout(
            title="Account Ownership: Current Trajectory vs Target",
            xaxis_title="Year",
            yaxis_title="% of Adults",
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Scenario comparison
    st.subheader("🔮 Scenario Analysis")
    
    scenario = st.radio(
        "Select Scenario",
        ["Base", "Optimistic", "Pessimistic"],
        horizontal=True
    )
    
    scenario_map = {
        'Base': 'base_forecast',
        'Optimistic': 'optimistic',
        'Pessimistic': 'pessimistic'
    }
    
    col_name = scenario_map[scenario]
    
    # Compare scenarios for both indicators
    comparison_data = []
    
    for indicator, name in [('ACC_OWNERSHIP', 'Account Ownership'), 
                           ('USG_DIGITAL_PAYMENT', 'Digital Payments')]:
        if indicator in forecasts:
            fc = forecasts[indicator]
            if not fc.empty:
                for _, row in fc.iterrows():
                    comparison_data.append({
                        'Indicator': name,
                        'Year': row['year'],
                        'Value': row[col_name]
                    })
    
    if comparison_data:
        df_compare = pd.DataFrame(comparison_data)
        
        fig = px.bar(
            df_compare,
            x='Year',
            y='Value',
            color='Indicator',
            barmode='group',
            title=f"{scenario} Scenario Projections",
            labels={'Value': '% of Adults'}
        )
        
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    # Key questions answered
    st.subheader("❓ Consortium's Key Questions")
    
    st.markdown("""
    <div class="insight-box">
    <h4>1. What drives financial inclusion in Ethiopia?</h4>
    <p><strong>Key Drivers:</strong></p>
    <ul>
        <li><strong>Mobile Money Platforms:</strong> Telebirr (54M users) and M-Pesa (10M users) are primary access channels</li>
        <li><strong>Infrastructure:</strong> 4G coverage expansion (35% → 58%), agent networks (15k → 85k agents)</li>
        <li><strong>Policy Framework:</strong> NFIS-II coordination, interoperability (EthSwitch), digital ID (Fayda)</li>
        <li><strong>Market Competition:</strong> Entry of M-Pesa driving innovation and customer choice</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="insight-box">
    <h4>2. How do events affect inclusion outcomes?</h4>
    <p><strong>Event Impact Analysis:</strong></p>
    <ul>
        <li><strong>Product Launches:</strong> High impact (+3-5pp) with 6-12 month lag</li>
        <li><strong>Policy Changes:</strong> Medium impact (+1-3pp) with 12-24 month lag</li>
        <li><strong>Infrastructure:</strong> Enabling effect (+2-3pp) with 3-6 month lag</li>
        <li><strong>Cumulative Effects:</strong> Multiple events reinforce each other</li>
    </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="insight-box">
    <h4>3. What are the projections for 2025-2027?</h4>
    <p><strong>Base Scenario Forecasts:</strong></p>
    <ul>
        <li><strong>2025:</strong> Account Ownership 52%, Digital Payments 38%</li>
        <li><strong>2026:</strong> Account Ownership 55%, Digital Payments 42%</li>
        <li><strong>2027:</strong> Account Ownership 58%, Digital Payments 46%</li>
    </ul>
    <p><strong>Assessment:</strong> Ethiopia is on track to meet NFIS-II targets by 2028 if current trends continue.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Download all forecasts
    st.subheader("📥 Export Data")
    
    if forecasts:
        # Combine all forecasts
        export_data = []
        for indicator, fc in forecasts.items():
            if not fc.empty:
                fc_copy = fc.copy()
                fc_copy['indicator'] = indicator
                export_data.append(fc_copy)
        
        if export_data:
            export_df = pd.concat(export_data, ignore_index=True)
            csv = export_df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download All Forecasts (CSV)",
                data=csv,
                file_name=f"ethiopia_fi_forecasts_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()
