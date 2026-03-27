import streamlit as st
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder

# --- 1. SETUP & STYLE (Custom CSS for the "Advanced" look) ---
st.set_page_config(page_title="AML Risk Analytics", page_icon="🛡️")

st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .stButton>button { 
        background-color: #ff4b4b; 
        color: white; 
        border-radius: 8px; 
        width: 100%;
        font-weight: bold;
    }
    .risk-card {
        padding: 15px; 
        border-radius: 10px; 
        background-color: white; 
        border-left: 5px solid #ff4b4b;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
        margin-bottom: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. LOAD ASSETS (The "Brain" and "Recipe") ---


@st.cache_resource
def load_assets():
    model = joblib.load('aml_model.pkl')
    features = joblib.load('features.pkl')
    return model, features


model, features = load_assets()

# --- 3. UI LAYOUT ---
st.title("🛡️ Advanced AML Risk Analytics")
st.write("Upload a transaction file to screen for money laundering patterns.")

uploaded_file = st.file_uploader(
    "Choose a CSV file (e.g., my_test_data.csv)", type="csv")

if uploaded_file:
    # Read the raw data
    df_raw = pd.read_csv(uploaded_file)
    df_proc = df_raw.copy()

    st.info("Processing features... Generating 'Hour' and 'Activity Count' columns.")

    # --- 4. FEATURE ENGINEERING (This fixes your error!) ---
    # Convert Timestamp to Hour
    if 'Timestamp' in df_proc.columns:
        df_proc['Timestamp'] = pd.to_datetime(df_proc['Timestamp'])
        df_proc['Hour'] = df_proc['Timestamp'].dt.hour
    else:
        df_proc['Hour'] = 0

    # Calculate Activity Count (Transaction Velocity)
    if 'From Bank' in df_proc.columns:
        df_proc['Sender_Activity_Count'] = df_proc.groupby(
            'From Bank').cumcount()
    else:
        df_proc['Sender_Activity_Count'] = 0

    # --- 5. ENCODING (Words to Numbers) ---
    le = LabelEncoder()
    cat_cols = ['Receiving Currency', 'Payment Currency', 'Payment Format']
    for col in cat_cols:
        if col in df_proc.columns:
            df_proc[col] = le.fit_transform(df_proc[col].astype(str))

    # --- 6. PREDICTION (AI + Business Rules) ---
    if st.button("🔍 Run Risk Analysis"):
        try:
            X_input = df_proc[features]

            # 1. Get AI Probability
            probabilities = model.predict_proba(X_input)[:, 1]

            results = []
            for i, prob in enumerate(probabilities):
                # THE OVERRIDE: Flag if AI is > 5% OR if Amount is huge OR if it's Bitcoin
                is_huge_amount = df_raw.iloc[i]['Amount Paid'] > 100000
                is_crypto = "Bitcoin" in str(
                    df_raw.iloc[i]['Payment Currency'])

                if prob >= 0.05 or is_huge_amount or is_crypto:
                    results.append("🚨 SUSPICIOUS")
                else:
                    results.append("✅ CLEAR")

            df_raw['Risk_Status'] = results
            suspicious = df_raw[df_raw['Risk_Status'] == "🚨 SUSPICIOUS"]

            if not suspicious.empty:
                st.error(
                    f"🚩 ALERT: {len(suspicious)} High-Risk Transactions Found")
                for _, row in suspicious.iterrows():
                    st.markdown(f"""
                        <div class="risk-card">
                            <b style="color:#ff4b4b;">CRITICAL RISK DETECTED</b><br>
                            <b>Account:</b> {row['Account']}<br>
                            <b>Amount:</b> {row['Amount Paid']} {row['Payment Currency']}<br>
                            <b>Reason:</b> {"Large Volume / Crypto Pattern" if row['Amount Paid'] > 100000 else "AI Model Match"}
                        </div>
                    """, unsafe_allow_html=True)
            else:
                st.success("No patterns matched.")

            st.dataframe(df_raw)

        except Exception as e:
            st.error(f"Analysis Error: {e}")
