# 📰 News Article Categorizer

An NLP system that classifies news articles into 4 categories — **World, Sports, Business, Sci/Tech** — using the AG News dataset, with an interactive Streamlit web app for live predictions.

## Project Overview

This project was built for SAIA_2163 (Theme 2: News Article Categorizer). It covers the full NLP pipeline: preprocessing, feature extraction, model training/comparison, and an interactive web application.

## Dataset

- **Source:** [AG News (Hugging Face)](https://huggingface.co/datasets/fancyzhx/ag_news)
- **Size:** 120,000 training samples, 7,600 test samples
- **Categories:** World, Sports, Business, Sci/Tech (balanced, 30,000 samples each in training)

## Methodology

1. **Preprocessing:** lowercasing, URL removal, punctuation/number removal, tokenization, stopword removal, lemmatization
2. **Feature extraction:**
   - TF-IDF (max 5,000 features, unigrams + bigrams)
   - Word2Vec (Skip-gram, 100 dimensions)
3. **Models trained:** Naive Bayes, Logistic Regression, SVM
4. **Best model:** SVM trained on TF-IDF features

## Repository Structure

```
├── NLP_PROJECT.ipynb              # Full notebook: preprocessing, feature extraction, model training
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── best_model_svm_tfidf.pkl       # Saved best model
├── tfidf_vectorizer.pkl           # Saved TF-IDF vectorizer
├── ag_news_sample.csv             # Training data sample (for app's Data Explorer)
├── ag_news_test_sample.csv        # Test data sample
├── model_comparison.csv           # Model evaluation metrics
├── best_model_confusion_matrix.npy
├── label_map.json                 # Maps label IDs to category names
└── README.md
```

## How to Run

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd <repo-folder>
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

4. Open the local URL shown in your terminal (typically `http://localhost:8501`)

## App Features

- **Home:** Project overview and key statistics
- **Text Analyzer:** Paste any news text and get an instant category prediction with confidence score
- **Data Explorer:** Browse and search the dataset by category or keyword
- **Visualizations:** Category distribution, word clouds, confusion matrix, model comparison chart, top words per category
- **Model Info:** Detailed performance metrics for all trained models

## Team

| Member | Role |
|---|---|
| Member 1 | Data preprocessing & feature extraction |
| Member 2 | Model training & evaluation |
| Member 3 | Streamlit web application |
| Member 4 | Visualizations, report, poster & presentation |

## License

This project was created for academic purposes (SAIA_2163, Universiti Teknologi Malaysia).
