import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# --- UI CONFIGURATION (PINK & PURPLE THEME) ---
st.set_page_config(page_title="InsightFlow Pink", page_icon="💖", layout="wide")

st.markdown("""
    <style>
    /* Background and Main Area */
    .stApp { background-color: #FFF0F5; } /* Lavender Blush */
    header[data-testid="stHeader"] { visibility: hidden; height: 0px; }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] { 
        background-color: #FFB6C1 !important; /* Light Pink */
        border-right: 2px solid #FF69B4; 
    }
    
    /* Global Typography */
    h1, h2, h3, h4, p, span, label { 
        color: #C71585 !important; /* Medium Violet Red */
        font-family: 'Inter', -apple-system, sans-serif; 
    }

    /* Vibrant Pink Buttons */
    .stButton>button {
        width: 100%; 
        background-color: #FF69B4; /* Hot Pink */
        color: white !important;
        border: none; 
        padding: 15px; 
        font-weight: 700; 
        border-radius: 25px; /* Rounded pill style */
        transition: 0.3s ease-in-out;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button:hover { 
        background-color: #FF1493; /* Deep Pink */
        transform: scale(1.02);
        box-shadow: 0 6px 12px rgba(255, 105, 180, 0.4);
    }

    /* Metric Values */
    div[data-testid="stMetricValue"] { 
        color: #FF1493 !important; 
        font-weight: 900; 
    }

    /* Custom Tabs */
    .stTabs [data-baseweb="tab-list"] { background-color: transparent; gap: 15px; }
    .stTabs [data-baseweb="tab"] { 
        background-color: #FFFFFF; 
        border: 2px solid #FFB6C1; 
        padding: 10px 25px; 
        border-radius: 15px; 
        color: #DB7093 !important;
    }
    .stTabs [aria-selected="true"] { 
        background-color: #FF69B4 !important; 
        color: white !important; 
        border: 2px solid #FF1493 !important;
    }
    
    /* Success/Info Boxes */
    .stAlert { border-radius: 15px; border: none; }
    </style>
    """, unsafe_allow_html=True)

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("<h1 style='text-align: center; font-size: 28px;'>🌸 INSIGHTFLOW</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Smart, Stylish Data Analytics</p>", unsafe_allow_html=True)
    st.markdown("---")
    st.write("### ✨ What can I do?")
    st.caption("I analyze your **Sales CSV** to find patterns and use AI to predict if a customer will buy in bulk!")
    st.markdown("---")
    uploaded_file = st.file_uploader("Upload your CSV file here", type=["csv"])
    use_demo = st.button("💝 Use Demo Data")
    st.markdown("---")
    st.write("### 📂 Perfect for:")
    st.caption("• Unit Price & Quantities")
    st.caption("• Customer ID tracking")
    st.caption("• Sales timestamps")

# --- MAIN CONTENT ---
if uploaded_file or use_demo:
    if 'df' not in st.session_state or use_demo:
        if use_demo:
            st.session_state.df = pd.DataFrame({
                'UnitPrice': np.random.uniform(10, 200, 500),
                'CustomerID': np.random.randint(50000, 55000, 500),
                'Country': ['Paris', 'Milan', 'London', 'New York'] * 125,
                'Quantity': np.concatenate([np.random.randint(1, 10, 350), np.random.randint(11, 150, 150)]),
                'InvoiceDate': pd.date_range(start='2026-01-01', periods=500, freq='H')
            })
        else:
            try:
                st.session_state.df = pd.read_csv(uploaded_file, encoding='ISO-8859-1')
            except:
                st.session_state.df = pd.read_csv(uploaded_file, encoding='cp1252')

    df = st.session_state.df

    st.markdown("<h2 style='text-align: left;'>Business Intelligence Hub ✨</h2>", unsafe_allow_html=True)
    
    # KPIs in Pink
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Sales Rows", f"{df.shape[0]:,}")
    m2.metric("Data Features", df.shape[1])
    m3.metric("Missing Bits", df.isna().sum().sum())
    m4.metric("Unique Queens", df.iloc[:, 1].nunique() if df.shape[1] > 1 else "N/A")

    tab1, tab2, tab3 = st.tabs(["📋 Data View", "📊 Pretty Charts", "🔮 Prediction Magic"])

    with tab1:
        st.write("### Browsing your Data")
        st.dataframe(df.head(100), use_container_width=True)
        
    with tab2:
        st.write("### Visual Distributions")
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            selected_feat = st.selectbox("Pick a metric to see its vibe:", num_cols)
            # Using Pinkish Plotly Theme
            fig = px.histogram(df, x=selected_feat, template="plotly_white", 
                               color_discrete_sequence=['#FF69B4'])
            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No numbers found to chart!")

    with tab3:
        st.write("### AI Bulk Prediction Engine")
        
        # Smart Mapping
        col_map = {
            'UnitPrice': next((c for c in df.columns if 'price' in c.lower()), 'UnitPrice'),
            'CustomerID': next((c for c in df.columns if 'customer' in c.lower() or 'id' in c.lower()), 'CustomerID'),
            'Quantity': next((c for c in df.columns if 'quant' in c.lower()), 'Quantity'),
            'Country': next((c for c in df.columns if 'country' in c.lower()), 'Country'),
            'InvoiceDate': next((c for c in df.columns if 'date' in c.lower()), 'InvoiceDate')
        }

        if col_map['UnitPrice'] not in df.columns or col_map['Quantity'] not in df.columns:
            st.error("I can't find Price or Quantity columns! Please check your file headers.")
        else:
            # Prep data
            df_p = df.copy().dropna(subset=[col_map['Quantity']])
            df_p[col_map['InvoiceDate']] = pd.to_datetime(df_p[col_map['InvoiceDate']], errors='coerce')
            df_p = df_p.dropna(subset=[col_map['InvoiceDate']])
            df_p['Hour'] = df_p[col_map['InvoiceDate']].dt.hour
            
            le = LabelEncoder()
            df_p['Country_Enc'] = le.fit_transform(df_p[col_map['Country']].astype(str))
            df_p['Is_Bulk'] = (df_p[col_map['Quantity']] > 10).astype(int)
            
            features = [col_map['UnitPrice'], 'Country_Enc', 'Hour']
            
            if st.button("💖 REVEAL AI PREDICTIONS"):
                try:
                    X = df_p[features].fillna(0)
                    y = df_p['Is_Bulk']
                    
                    if len(y.unique()) < 2:
                        st.warning("Need more variety in the Quantity column!")
                    else:
                        with st.spinner("Consulting the AI..."):
                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)
                            
                            clf = xgb.XGBClassifier(base_score=0.5, eval_metric='logloss', random_state=42)
                            clf.fit(X_train, y_train)
                            
                            st.success("Analysis Complete, Darling! 🎀")
                            
                            c1, c2 = st.columns(2)
                            with c1:
                                st.write("**Top Influencers**")
                                st.bar_chart(pd.Series(clf.feature_importances_, index=features))
                            
                            with c2:
                                st.write("**AI Logic (SHAP)**")
                                # SHAP Fix
                                def model_predict(data):
                                    return clf.predict_proba(data)[:, 1]

                                explainer = shap.Explainer(model_predict, X_train.iloc[:50, :])
                                shap_values = explainer(X_test.iloc[:50, :])
                                
                                fig, ax = plt.subplots(facecolor='none')
                                shap.plots.beeswarm(shap_values, show=False)
                                plt.gcf().set_facecolor('#FFF0F5')
                                st.pyplot(fig)
                except Exception as e:
                    st.error(f"Something went wrong: {str(e)}")
else:
    st.markdown("<h1 style='text-align: center; margin-top: 150px;'>Ready to Shine? 💖</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #DB7093;'>Upload a CSV to start your intelligence journey.</p>", unsafe_allow_html=True)