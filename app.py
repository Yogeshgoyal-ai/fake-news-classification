import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import string
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import io

# NLTK Downloads
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Load model and vectorizer
@st.cache_resource
def load_models():
    model = joblib.load('fake_news_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

model, vectorizer = load_models()

# Text cleaning
def clean_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation + string.digits))
    
    tokens = word_tokenize(text)
    
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words and word.isalpha() and len(word) > 2]
    
    return ' '.join(tokens)

# Prediction
def predict(text):
    cleaned = clean_text(text)
    vect = vectorizer.transform([cleaned])
    pred = model.predict(vect)[0]
    prob = model.predict_proba(vect)[0]
    
    label = 'REAL' if pred == 1 else 'FAKE'
    confidence = max(prob) * 100
    
    # Explanation
    coefficients = model.coef_[0]
    feature_names = vectorizer.get_feature_names_out()
    input_features = vect.toarray()[0]
    contrib = coefficients * input_features
    top_contrib_idx = contrib.argsort()[-10:][::-1]
    explanation = [(feature_names[i], contrib[i]) for i in top_contrib_idx if contrib[i] != 0]
    
    return label, confidence, explanation, cleaned

# Streamlit App
st.title('Fake News Classifier')
st.markdown('Enter news article text to classify as **FAKE** or **REAL**. Built with NLP and ML.')

article_text = st.text_area('Article Text:', height=300)

if st.button('Classify'):
    if article_text:
        with st.spinner('Analyzing...'):
            label, confidence, explanation, cleaned = predict(article_text)
        
        st.success(f'Prediction: **{label}** (Confidence: {confidence:.2f}%)')
        
        st.subheader('Explanation (Top Contributing Features)')
        exp_df = pd.DataFrame(explanation, columns=['Feature', 'Contribution'])
        st.table(exp_df)
        
        # Word Cloud for input
        st.subheader('Word Cloud of Cleaned Input Text')
        if cleaned:
            wordcloud = WordCloud(width=800, height=400, background_color='white').generate(cleaned)
            fig, ax = plt.subplots()
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            st.pyplot(fig)
        else:
            st.info('No words after cleaning.')
    else:
        st.warning('Please enter text.')

st.sidebar.title('About')
st.sidebar.info('This app uses a trained Logistic Regression model on TF-IDF features. See repo for details.'