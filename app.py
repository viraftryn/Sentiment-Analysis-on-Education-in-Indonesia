import streamlit as st
import pandas as pd
import pickle
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import matplotlib.pyplot as plt
import seaborn as sns

@st.cache_resource
def download_nltk_data():
    try:
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
    except:
        pass

download_nltk_data()

@st.cache_resource
def load_models():
    try:
        with open('svm_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found! Please train and save the model first.")
        return None, None
    
def text_cleansing(text):
    """Clean and normalize text"""
    clean_text = text.lower()
    clean_text = re.sub(r'http[s]?://\S+', '', clean_text)
    clean_text = re.sub(r'@[a-zA-Z0-9_]+', '', clean_text)
    clean_text = re.sub(r"[^\w\s]", "", clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text)
    clean_text = re.sub(r"\d+", "", clean_text)
    return clean_text

def preprocess_text(text):
    """Complete preprocessing pipeline"""
    # Stopwords and lemmatizer
    list_stopwords = set(stopwords.words('indonesian'))
    custom_stopwords = {'sih', 'nya', 'tuh', 'nih', 'ya'}
    list_stopwords.update(custom_stopwords)
    
    lemmatizer = WordNetLemmatizer()
    
    # Word mapping dictionary
    mapped_word = {
        "ga": "tidak", "gak": "tidak", "nggak": "tidak", "gk": "tidak",
        "klo": "kalau", "kalo": "kalau", "yg": "yang", "jg": "juga",
        "jt": "juta", "dg": "dong", "krn": "karena", "pa": "bapak",
        "pak": "bapak", "jd": "jadi", "tdk": "tidak",
        "ukt": "uang kuliah tunggal", "byk": "banyak",
        "indo": "Indonesia", "kek": "kayak", "ortu": "orang tua",
        "aja": "saja", "tp": "tapi", "org": "orang", "dgn": "dengan",
        "dr": "dari", "bgt": "banget", "utk": "untuk",
        "ptn": "perguruan tinggi negeri", "pinjol": "pinjaman online",
        "udah": "sudah", "emang": "memang"
    }
    
    # Clean text
    clean_text = text_cleansing(text)
    
    # Tokenize
    tokens = word_tokenize(clean_text)
    
    # Remove stopwords
    filtered_tokens = [word for word in tokens if word not in list_stopwords]
    
    # Lemmatize
    lemmatized = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    
    # Map words
    corrected = [mapped_word.get(word, word) for word in lemmatized]
    
    # Join back to string
    text_str = ' '.join(corrected)
    
    # Additional cleaning
    text_str = re.sub(r'\b(lo|lu|gw)\b', '', text_str)
    text_str = re.sub(r'\b(s|amp)\b', '', text_str)
    text_str = re.sub(r'\b(prabowo)\b', '', text_str)
    text_str = text_cleansing(text_str)
    
    # Final tokenization and stopword removal
    final_tokens = word_tokenize(text_str)
    final_tokens = [word for word in final_tokens if word not in list_stopwords]
    final_tokens = [lemmatizer.lemmatize(word) for word in final_tokens]
    
    return ' '.join(final_tokens)

def main():
    st.set_page_config(
        page_title="Sentiment Analysis - Education in Indonesia",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 Sentiment Analysis on Education in Indonesia")
    st.markdown("Analyze public opinions about education using SVM model with TF-IDF")
    
    # Load models
    model, vectorizer = load_models()
    
    if model is None or vectorizer is None:
        st.warning("⚠️ Models not loaded. Please ensure 'svm_model.pkl' and 'tfidf_vectorizer.pkl' are in the same directory.")
        st.info("Run the training script first to generate these files.")
        return
    
    # Sidebar
    st.sidebar.header("About")
    st.sidebar.info(
        "This app uses a Support Vector Machine (SVM) model trained on "
        "Indonesian text data to classify sentiments about education topics."
    )
    
    st.sidebar.header("Model Info")
    st.sidebar.write("- **Algorithm:** SVM with Linear Kernel")
    st.sidebar.write("- **Vectorization:** TF-IDF")
    st.sidebar.write("- **Language:** Indonesian")
    
    # Main content
    tab1, tab2 = st.tabs(["Single Prediction", "Batch Prediction"])
    
    with tab1:
        st.header("Single Text Analysis")
        
        user_input = st.text_area(
            "Enter text to analyze:",
            height=150,
            placeholder="Masukkan teks tentang pendidikan di Indonesia..."
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            predict_button = st.button("🔍 Analyze Sentiment", type="primary")
        
        if predict_button and user_input:
            with st.spinner("Processing..."):
                # Preprocess
                processed_text = preprocess_text(user_input)
                
                # Vectorize
                text_tfidf = vectorizer.transform([processed_text])
                
                # Predict
                prediction = model.predict(text_tfidf)[0]
                
                # Sentiment result with color coding
                st.subheader(
                    "Sentiment Result",
                    help = "**POSITIVE**: The text expresses favorable opinions about education | **NEGATIVE**: The text expresses unfavorable opinions or complaints | **NEUTRAL**: The text is balanced or factual without clear sentiment"
                )
                if prediction.lower() == 'positive':
                    st.success(f"**{prediction.upper()}** 😊")
                elif prediction.lower() == 'negative':
                    st.error(f"**{prediction.upper()}** 😞")
                else:
                    st.info(f"**{prediction.upper()}** 😐")
        
        elif predict_button:
            st.warning("Please enter some text to analyze.")
    
    with tab2:
        st.header("Batch Analysis")
        st.write("Upload a CSV or Excel file with a 'text' column for batch prediction")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx'],
            help="File should contain a column named 'text' or 'full_text'"
        )
        
        if uploaded_file is not None:
            try:
                # Read file
                if uploaded_file.name.endswith('.csv'):
                    df = pd.read_csv(uploaded_file)
                else:
                    df = pd.read_excel(uploaded_file)
                
                st.write(f"Loaded {len(df)} rows")
                
                # Find text column
                text_col = None
                for col in ['text', 'full_text', 'Text', 'Full_text']:
                    if col in df.columns:
                        text_col = col
                        break
                
                if text_col is None:
                    st.error("No 'text' or 'full_text' column found in the file")
                else:
                    if st.button("🚀 Analyze All", type="primary"):
                        with st.spinner("Processing batch predictions..."):
                            # Preprocess all texts
                            df['processed_text'] = df[text_col].apply(preprocess_text)
                            
                            # Vectorize
                            texts_tfidf = vectorizer.transform(df['processed_text'])
                            
                            # Predict
                            df['sentiment'] = model.predict(texts_tfidf)
                            
                            st.success("Analysis Complete!")
                            
                            # Show results
                            st.subheader("Results Preview")
                            st.dataframe(df[[text_col, 'sentiment']].head(10))
                            
                            # Statistics
                            st.subheader("Sentiment Distribution")
                            sentiment_counts = df['sentiment'].value_counts()
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                fig, ax = plt.subplots(figsize=(8, 6))
                                sentiment_counts.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c', '#3498db'])
                                ax.set_xlabel('Sentiment')
                                ax.set_ylabel('Count')
                                ax.set_title('Sentiment Distribution')
                                plt.xticks(rotation=0)
                                st.pyplot(fig)
                            
                            with col2:
                                st.metric("Total Texts", len(df))
                                for sentiment, count in sentiment_counts.items():
                                    percentage = (count / len(df)) * 100
                                    st.metric(sentiment, f"{count} ({percentage:.1f}%)")
                            
                            # Download results
                            csv = df.to_csv(index=False)
                            st.download_button(
                                label="📥 Download Results as CSV",
                                data=csv,
                                file_name="sentiment_analysis_results.csv",
                                mime="text/csv"
                            )
                            
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")

if __name__ == "__main__":
    main()