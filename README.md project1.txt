# Fake News Classifier

![Fake News Classifier Banner](images/banner.png) <!-- Assume you create a simple banner image using tools like Canva or generate via code -->

A professional machine learning project for classifying news articles as fake or real using Natural Language Processing (NLP) techniques. This repository implements data cleaning, feature extraction with TF-IDF, model training (including Logistic Regression, Naive Bayes, and Random Forest with hyperparameter tuning), evaluation, and a Streamlit web app for real-time predictions.

## Table of Contents
- [Introduction](#introduction)
- [Features](#features)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [Model Details](#model-details)
- [Results](#results)
- [Visualizations](#visualizations)
- [Contributing](#contributing)
- [License](#license)

## Introduction
Fake news detection is crucial in the era of misinformation. This project uses NLP to preprocess text, vectorize it, and train classifiers to distinguish between fake and real news articles. It includes:
- A comprehensive Jupyter notebook for end-to-end workflow.
- Multiple ML models with cross-validation and tuning.
- Visualizations for insights (e.g., word clouds, confusion matrices).
- A deployable Streamlit app for user-friendly predictions.

Built with Python, scikit-learn, NLTK, and Streamlit.

## Features
- Text preprocessing: Tokenization, stopword removal, lemmatization.
- Feature engineering: TF-IDF vectorization.
- Models: Logistic Regression, Multinomial Naive Bayes, Random Forest.
- Evaluation: Accuracy, F1-score, ROC-AUC, confusion matrix.
- Hyperparameter tuning via GridSearchCV.
- Interactive web app with prediction explanations.
- Data visualizations: Word clouds, feature importance, ROC curves.

## Dataset
The dataset is sourced from a public GitHub repository (inspired by Kaggle's Fake News dataset):  
[Fake or Real News CSV](https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv)  
- ~6,335 articles.
- Columns: `title`, `text`, `label` (FAKE/REAL).
- Balanced classes.