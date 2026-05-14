import streamlit as st
import pandas as pd
import requests

st.set_page_config(page_title="Recommendation System using Collaborative Filtering", page_icon="✨", layout="wide")

API_URL = "http://localhost:8000"

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    
    .stApp { background-color: #0E1117; color: #FAFAFA; }
    
    
    h1, h2, h3 { color: #E2E8F0; font-weight: 600; letter-spacing: -0.5px; }
    .title-highlight { color: #3B82F6; } 
    
    
    .stButton>button {
        background-color: #3B82F6;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover { background-color: #2563EB; box-shadow: 0 4px 12px rgba(59, 130, 246, 0.4); }
    
    
    .stDataFrame { border-radius: 10px; overflow: hidden; border: 1px solid #334155; }
    
    
    #MainMenu {visibility: hidden;}
    header {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'username' not in st.session_state:
    st.session_state['username'] = None

if not st.session_state['logged_in']:
    st.markdown("<h1 style='text-align: center; margin-top: 50px;'>Recommender System <span class='title-highlight'>Using Collaborative Filtering</span></h1>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        tab1, tab2 = st.tabs(["Secure Login", "Create Account"])
        
        with tab1:
            with st.form("login_form"):
                log_user = st.text_input("Username")
                log_pass = st.text_input("Password", type="password")
                if st.form_submit_button("Login", use_container_width=True):
                    try:
                        res = requests.post(f"{API_URL}/login", json={"username": log_user, "password": log_pass})
                        if res.status_code == 200:
                            st.session_state['logged_in'] = True
                            st.session_state['username'] = log_user
                            st.rerun()
                        else:
                            st.error("Invalid credentials. Please try again.")
                    except requests.exceptions.ConnectionError:
                        st.error("Backend server is not running. Please start it on Terminal 1.")
                        
        with tab2:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username")
                new_pass = st.text_input("Choose Password", type="password")
                if st.form_submit_button("Create Account", use_container_width=True):
                    try:
                        res = requests.post(f"{API_URL}/signup", json={"username": new_user, "password": new_pass})
                        if res.status_code == 200:
                            st.success("Account created. You may now log in.")
                        else:
                            st.error(res.json().get('detail', 'Error creating account'))
                    except requests.exceptions.ConnectionError:
                        st.error("Backend server is not running. Please start it on Terminal 1.")
    st.stop()

st.sidebar.markdown(f"### 👤 {st.session_state['username']}")
st.sidebar.markdown("---")
choice = st.sidebar.radio("Navigation", ["Data Upload", "Data History"])
st.sidebar.markdown("---")
if st.sidebar.button("Log Out"):
    st.session_state['logged_in'] = False
    st.session_state['username'] = None
    st.rerun()

if choice == "Data Upload":
    st.markdown("<h2>Data <span class='title-highlight'>Upload</span></h2>", unsafe_allow_html=True)
    
    
    uploaded_file = st.file_uploader("Drop your dataset here (.csv or .xlsx)", type=["xlsx", "csv"])
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
            st.dataframe(df.head(3), use_container_width=True)
            
            st.markdown("### Feature Mapping")
            cols = df.columns.tolist()
            c1, c2, c3 = st.columns(3)
            with c1: user_col = st.selectbox("User Entity Column", cols, index=0)
            with c2: item_col = st.selectbox("Item Entity Column", cols, index=1 if len(cols)>1 else 0)
            with c3: rating_col = st.selectbox("Rating Signal Column", cols, index=2 if len(cols)>2 else 0)
            
            project_name = st.text_input("Model Alias (e.g., 'Q3 Retail Electronics')")
            
            if st.button("Initialize Training Pipeline", type="primary"):
                if not project_name:
                    st.warning("Please provide a Model Alias.")
                else:
                    with st.spinner("Compiling data and executing SVD algorithm..."):
                        uploaded_file.seek(0)
                        
                        files = {"file": (uploaded_file.name, uploaded_file, "text/csv" if uploaded_file.name.endswith('.csv') else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")}
                        data = {
                            "username": st.session_state['username'],
                            "project_name": project_name,
                            "user_col": user_col,
                            "item_col": item_col,
                            "rating_col": rating_col
                        }
                        
                        response = requests.post(f"{API_URL}/train", data=data, files=files)
                        
                        if response.status_code == 200:
                            res_data = response.json()
                            st.success(f"✅ {res_data['message']}")
                            
                            st.markdown("### 📊 Initial Inference Test")
                            st.write(f"Sample predictions generated for user: **{res_data['sample_user']}**")
                            
                            df_preds = pd.DataFrame(res_data['top_predictions'])
                            df_preds.columns = ["Recommended Item", "Predicted Score"]
                            df_preds.index = df_preds.index + 1  
                            df_preds.index.name = "Rank"
                            
                            st.table(df_preds)
                        else:
                            st.error(f"Backend Error: {response.text}")
        except Exception as e:
            st.error(f"Could not read file: {e}")

elif choice == "Data History":
    st.markdown("<h2>Data <span class='title-highlight'>History</span></h2>", unsafe_allow_html=True)
    
    with st.spinner("Fetching data from backend..."):
        try:
            res = requests.get(f"{API_URL}/history/{st.session_state['username']}")
            
            if res.status_code == 200:
                history = res.json()
                if not history:
                    st.info("No data uploads found. Head to the Data Upload section to begin.")
                else:
                    for record in history:
                        raw_date = str(record.get('upload_date', 'Unknown Date'))
                        date_str = raw_date.split('T')[0] if 'T' in raw_date else raw_date.split(' ')[0]
                        project_name = record.get('project_name', 'Untitled Project')
                        
                        with st.expander(f"📌 {project_name} — {date_str}"):
                            c1, c2 = st.columns(2)
                            c1.metric("Source File", record.get('filename', 'Unknown'))
                            c2.metric("Valid Datapoints", f"{record.get('row_count', 0):,}")
                            
                            df_saved = pd.DataFrame(record.get('data', []))
                            if not df_saved.empty:
                                st.dataframe(df_saved.head(), use_container_width=True)
                                
                                csv = df_saved.to_csv(index=False).encode('utf-8')
                                st.download_button(
                                    label="⬇️ Download Cleaned Data",
                                    data=csv,
                                    file_name=f"{project_name}_cleaned.csv",
                                    mime="text/csv",
                                    key=f"dl_{record['_id']}"
                                )
                            else:
                                st.warning("No data rows found for this model.")
            else:
                st.error(f"Backend Error [{res.status_code}]: {res.text}")
                
        except requests.exceptions.ConnectionError:
            st.error("🚨 Critical: Could not connect to the backend. Is your FastAPI server running in Terminal 1?")