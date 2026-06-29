import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import re
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="News Article Categorizer",
    page_icon="📰",
    layout="wide"
)

# ----------------------------
# Retro Wire Service theme styling
# ----------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Raleway:wght@400;500;600;700&display=swap');

.stApp {
    background-color: #EDE3D0;
}

h1, h2, h3 {
    font-family: 'Raleway', sans-serif !important;
    color: #5C2415 !important;
    letter-spacing: 0.5px;
}

p, label, span, div {
    font-family: 'Raleway', sans-serif;
    color: #6B2E1F;
}

[data-testid="stSidebar"] {
    background-color: #F7F1E3;
    border-right: 1.5px solid #B89B6E;
}

[data-testid="stSidebar"] h1 {
    color: #5C2415 !important;
    font-size: 20px !important;
}

.stButton button {
    background-color: #A8401F;
    border: none;
    border-radius: 4px;
    color: #F7F1E3;
    font-weight: 700;
    letter-spacing: 0.5px;
    padding: 0.5rem 1.5rem;
    transition: all 0.15s ease;
    font-family: 'Raleway', sans-serif;
}

.stButton button:hover {
    background-color: #7A2D15;
    color: #F7F1E3;
}

[data-testid="stMetric"] {
    background-color: #F7F1E3;
    border: 1.5px solid #B89B6E;
    border-radius: 6px;
    padding: 1rem;
}

[data-testid="stMetricLabel"] {
    color: #8A6D43 !important;
}

[data-testid="stMetricValue"] {
    color: #5C2415 !important;
    font-family: 'Raleway', sans-serif !important;
    font-weight: 700 !important;
}

div[data-baseweb="select"] > div {
    border-radius: 4px !important;
    border-color: #B89B6E !important;
}

.stTextArea textarea, .stTextInput input {
    border-radius: 4px !important;
    border-color: #B89B6E !important;
    background-color: #FFFFFF !important;
    font-family: 'Raleway', sans-serif !important;
    color: #6B2E1F !important;
}

[data-testid="stDataFrame"] {
    border-radius: 4px;
    overflow: hidden;
    border: 1.5px solid #B89B6E;
}

.stAlert {
    border-radius: 4px;
}

[data-testid="stExpander"] {
    border-radius: 4px;
    border: 1.5px solid #B89B6E !important;
}

[role="radiogroup"] label {
    background-color: #F7F1E3;
    border-radius: 4px;
    padding: 6px 14px;
    margin-bottom: 6px;
    border: 1px solid #B89B6E;
}

[role="radiogroup"] label:hover {
    border: 1px solid #A8401F;
}

hr {
    border-top: 3px double #3A2B1A;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# A vintage wire-service color palette reused across charts
# ----------------------------
COQUETTE_PALETTE = ["#A8401F", "#2F6B5E", "#8A6D43", "#B89B6E"]

# ----------------------------
# Load model, vectorizer, and supporting data (cached so it only loads once)
# ----------------------------
@st.cache_resource
def load_model_and_vectorizer():
    model = joblib.load("best_model_svm_tfidf.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

@st.cache_data
def load_supporting_data():
    train_df = pd.read_csv("ag_news_sample.csv")
    test_df = pd.read_csv("ag_news_test_sample.csv")
    comparison_df = pd.read_csv("model_comparison.csv")
    cm = np.load("best_model_confusion_matrix.npy")
    with open("label_map.json") as f:
        label_map = {int(k): v for k, v in json.load(f).items()}
    return train_df, test_df, comparison_df, cm, label_map

model, vectorizer = load_model_and_vectorizer()
train_df, test_df, comparison_df, best_cm, label_map = load_supporting_data()
label_names = [label_map[i] for i in sorted(label_map.keys())]

# ----------------------------
# Text cleaning (MUST match the cleaning used during training)
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ----------------------------
# Sidebar navigation
# ----------------------------
st.sidebar.title("📰 News Categorizer")
st.sidebar.caption("est. category sorter \u2014 wire desk")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Text Analyzer", "Data Explorer", "Visualizations", "Model Info"]
)

# ============================================================
# PAGE 1: HOME
# ============================================================
if page == "Home":
    st.title("📰 News Article Categorizer")
    st.caption("filing headlines since the dawn of dial-up")
    st.markdown("""
    Welcome! This app uses a machine learning model to automatically classify
    news articles into one of **4 categories**: World, Sports, Business, and Sci/Tech.

    ### How it works
    1. Go to **Text Analyzer** and paste a news headline or article snippet
    2. The app cleans your text the same way our training data was cleaned
    3. A trained **SVM model with TF-IDF features** predicts the most likely category
    4. You'll see the prediction along with a confidence indicator

    ### Project details
    - **Dataset:** AG News (120,000 training articles, 4 balanced categories)
    - **Feature extraction:** TF-IDF and Word2Vec (Skip-gram) were compared
    - **Models tested:** Naive Bayes, Logistic Regression, SVM
    - **Best model:** SVM trained on TF-IDF features

    Use the sidebar to explore the dataset, see visualizations, or check
    detailed model performance.
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Categories", len(label_names))
    col2.metric("Training Samples", f"{len(train_df):,}")
    col3.metric("Test Samples", f"{len(test_df):,}")
    best_row = comparison_df.sort_values("F1-Score", ascending=False).iloc[0]
    col4.metric("Best Model F1", f"{best_row['F1-Score']:.3f}")

# ============================================================
# PAGE 2: TEXT ANALYZER
# ============================================================
elif page == "Text Analyzer":
    st.title("🔍 Text Analyzer")
    st.markdown("Paste a news headline or short article below to classify it.")

    user_text = st.text_area(
        "Enter news text here:",
        height=150,
        placeholder="e.g. The central bank raised interest rates again on Thursday amid inflation concerns..."
    )

    if st.button("Predict Category", type="primary"):
        if not user_text.strip():
            st.warning("Please enter some text first.")
        else:
            cleaned = clean_text(user_text)
            vec = vectorizer.transform([cleaned])
            prediction = model.predict(vec)[0]
            predicted_label = label_map[prediction]

            # LinearSVC has no predict_proba by default, use decision_function as a confidence proxy
            scores = model.decision_function(vec)[0]
            exp_scores = np.exp(scores - np.max(scores))
            probs = exp_scores / exp_scores.sum()
            confidence = np.max(probs) * 100

            st.success(f"**Predicted Category: {predicted_label}**")
            st.metric("Confidence", f"{confidence:.1f}%")

            st.markdown("#### Confidence breakdown across all categories")
            prob_df = pd.DataFrame({
                "Category": label_names,
                "Confidence (%)": probs * 100
            }).sort_values("Confidence (%)", ascending=False)
            st.bar_chart(prob_df.set_index("Category"))

            with st.expander("See cleaned text used for prediction"):
                st.code(cleaned)

# ============================================================
# PAGE 3: DATA EXPLORER
# ============================================================
elif page == "Data Explorer":
    st.title("📊 Data Explorer")
    st.markdown("Browse the AG News dataset used to train this model.")

    selected_category = st.selectbox(
        "Filter by category:",
        ["All"] + label_names
    )

    if selected_category == "All":
        display_df = train_df
    else:
        cat_id = [k for k, v in label_map.items() if v == selected_category][0]
        display_df = train_df[train_df["label"] == cat_id]

    st.write(f"Showing {len(display_df):,} articles")
    st.dataframe(display_df[["text", "label"]].head(100), use_container_width=True)

    st.markdown("#### Search articles by keyword")
    keyword = st.text_input("Search keyword:")
    if keyword:
        results = display_df[display_df["text"].str.contains(keyword, case=False, na=False)]
        st.write(f"Found {len(results)} matching articles")
        st.dataframe(results[["text", "label"]].head(50), use_container_width=True)

# ============================================================
# PAGE 4: VISUALIZATIONS
# ============================================================
elif page == "Visualizations":
    st.title("📈 Visualizations")

    # --- Class distribution ---
    st.markdown("### 1. Category Distribution")
    dist = train_df["label"].map(label_map).value_counts()
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    fig1.patch.set_facecolor("#FBEAF0")
    ax1.set_facecolor("#FFFFFF")
    sns.barplot(x=dist.index, y=dist.values, ax=ax1, palette=COQUETTE_PALETTE)
    ax1.set_xlabel("Category", color="#4B1528")
    ax1.set_ylabel("Number of Articles", color="#4B1528")
    ax1.set_title("Article Count per Category", color="#4B1528")
    ax1.tick_params(colors="#4B1528")
    st.pyplot(fig1)

    # --- Word cloud per category ---
    st.markdown("### 2. Word Cloud by Category")
    wc_category = st.selectbox("Choose category for word cloud:", label_names)
    cat_id = [k for k, v in label_map.items() if v == wc_category][0]
    text_blob = " ".join(train_df[train_df["label"] == cat_id]["text"].astype(str).apply(clean_text))
    if text_blob.strip():
        wc = WordCloud(width=800, height=400, background_color="#FFFFFF", colormap="RdPu").generate(text_blob)
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.imshow(wc, interpolation="bilinear")
        ax2.axis("off")
        st.pyplot(fig2)

    # --- Confusion matrix ---
    st.markdown("### 3. Confusion Matrix (Best Model)")
    fig3, ax3 = plt.subplots(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="RdPu",
                xticklabels=label_names, yticklabels=label_names, ax=ax3)
    ax3.set_xlabel("Predicted")
    ax3.set_ylabel("Actual")
    st.pyplot(fig3)

    # --- Model comparison ---
    st.markdown("### 4. Model Comparison")
    fig4, ax4 = plt.subplots(figsize=(8, 4))
    fig4.patch.set_facecolor("#FBEAF0")
    ax4.set_facecolor("#FFFFFF")
    sns.barplot(data=comparison_df, x="Model", y="F1-Score", ax=ax4, palette=COQUETTE_PALETTE)
    ax4.set_xticklabels(ax4.get_xticklabels(), rotation=30, ha="right", color="#4B1528")
    ax4.set_title("F1-Score Comparison Across Models", color="#4B1528")
    ax4.tick_params(colors="#4B1528")
    st.pyplot(fig4)

    # --- Top words per category (5th visualization) ---
    st.markdown("### 5. Top Words per Category")
    top_words_category = st.selectbox("Choose category for top words:", label_names, key="top_words")
    cat_id2 = [k for k, v in label_map.items() if v == top_words_category][0]
    words = " ".join(train_df[train_df["label"] == cat_id2]["text"].astype(str).apply(clean_text)).split()
    common_words = Counter(words).most_common(15)
    words_df = pd.DataFrame(common_words, columns=["Word", "Count"])
    fig5, ax5 = plt.subplots(figsize=(8, 5))
    fig5.patch.set_facecolor("#FBEAF0")
    ax5.set_facecolor("#FFFFFF")
    sns.barplot(data=words_df, x="Count", y="Word", ax=ax5, color="#ED93B1")
    ax5.set_title(f"Top 15 Words in {top_words_category}", color="#4B1528")
    ax5.tick_params(colors="#4B1528")
    st.pyplot(fig5)

# ============================================================
# PAGE 5: MODEL INFO
# ============================================================
elif page == "Model Info":
    st.title("🧠 Model Info")

    st.markdown("### Model Comparison Table")
    st.dataframe(
        comparison_df.sort_values("F1-Score", ascending=False).style.highlight_max(
            subset=["Accuracy", "Precision", "Recall", "F1-Score"], color="#F4C0D1"
        ),
        use_container_width=True
    )

    best_row = comparison_df.sort_values("F1-Score", ascending=False).iloc[0]
    st.markdown(f"### 🏆 Best Performing Model: **{best_row['Model']}**")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{best_row['Accuracy']:.3f}")
    col2.metric("Precision", f"{best_row['Precision']:.3f}")
    col3.metric("Recall", f"{best_row['Recall']:.3f}")
    col4.metric("F1-Score", f"{best_row['F1-Score']:.3f}")

    st.markdown("### Confusion Matrix")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="RdPu",
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

    st.markdown("""
    ### Methodology Summary
    - **Feature extraction:** TF-IDF (max 5,000 features, unigrams + bigrams) and Word2Vec
      (Skip-gram, 100 dimensions) were both implemented and compared.
    - **Classification models:** Naive Bayes, Logistic Regression, and SVM were trained and evaluated.
    - **Best combination:** SVM trained on TF-IDF features gave the strongest balance of
      accuracy and generalization, since TF-IDF captures distinctive keywords well in short
      news text, whereas averaged Word2Vec vectors lose some discriminative signal.
    """)
