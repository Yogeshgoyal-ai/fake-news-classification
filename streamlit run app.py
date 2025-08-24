- Enter article text in the web interface to get predictions, confidence, and explanations.

### Prediction Example
Input: "The sky is blue and climate change is a hoax."  
Output: FAKE (Confidence: 85.3%) with top contributing features.

## Model Details
- **Preprocessing**: NLTK for cleaning (lowercase, punctuation removal, tokenization, lemmatization, stopword removal).
- **Vectorization**: TF-IDF with max_features=5000.
- **Models**:
- Logistic Regression (best performer).
- Multinomial Naive Bayes.
- Random Forest with GridSearchCV tuning.
- **Evaluation**: 5-fold cross-validation, metrics on test set.
- **Explanation**: Feature coefficients for interpretability.

Trained models are saved as pickle files. Re-train via notebook if needed.

## Results
- Logistic Regression: Accuracy ~92%, F1 ~0.91
- Naive Bayes: Accuracy ~89%, F1 ~0.88
- Random Forest: Accuracy ~90%, F1 ~0.89  
(Results may vary slightly based on random state.)

See notebook for detailed metrics and ROC curves.

## Visualizations
Generated in the notebook and saved to `/images`:

- **Word Clouds**:
![Word Cloud Fake](images/wordcloud_fake.png)
![Word Cloud Real](images/wordcloud_real.png)

- **Confusion Matrix** (Logistic Regression):
![Confusion Matrix](images/confusion_matrix.png)

- **ROC Curve**:
![ROC Curve](images/roc_curve.png)

- **Feature Importance** (Random Forest):
![Feature Importance](images/feature_importance.png)

## Contributing
Contributions welcome! Fork the repo, create a branch, and submit a PR.  
- Report issues via GitHub Issues.
- Follow PEP8 for code style.

## License
MIT License. See [LICENSE](LICENSE) for details.