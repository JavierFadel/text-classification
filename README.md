# Text Classification: IMDB Movie Reviews Sentiment Analysis

**Author:** Javier Fadel Maestrodiaz, A11.2022.14381  
**Version:** 1.0

## Project Overview

This project implements a comprehensive sentiment analysis system for movie reviews using machine learning algorithms. The system analyzes IMDB movie reviews to automatically classify sentiments as positive or negative, providing valuable insights for understanding public opinion about films.

### Business Problem
In the digital age, understanding customer sentiment is crucial for:
- **Movie Studios**: Gauge audience reception for strategic decisions
- **Streaming Platforms**: Improve recommendation systems
- **Critics & Reviewers**: Analyze sentiment trends in film criticism
- **Marketing Teams**: Develop data-driven promotional strategies

### Dataset
- **Source**: Kaggle IMDB Dataset of 50K Movie Reviews
- **Size**: 50,000 balanced movie reviews
- **Distribution**: 25,000 positive + 25,000 negative reviews
- **Format**: CSV with review text and sentiment labels

## Technical Overview

### Machine Learning Algorithms
The project implements and compares three different classification algorithms:

1. **Multinomial Naive Bayes**
   - Probabilistic classifier based on Bayes' theorem
   - Excellent baseline for text classification
   - Fast training and prediction

2. **Logistic Regression**
   - Linear classifier with probabilistic output
   - Interpretable coefficients
   - ROC curve analysis for threshold optimization

3. **Linear Support Vector Classifier (SVC)**
   - Maximum margin classifier
   - Hyperparameter tuning with GridSearchCV
   - Optimal for high-dimensional sparse data

### Text Preprocessing Pipeline
```python
# Comprehensive text cleaning process
def preprocess_text(text):
    # 1. Lowercasing for normalization
    # 2. HTML tag removal (<br /> tags)
    # 3. Non-alphabetic character removal
    # 4. Tokenization using NLTK
    # 5. Stopword removal (English)
    # 6. Lemmatization for word normalization
    return cleaned_text
```

### Feature Engineering
- **TF-IDF Vectorization**: Term Frequency-Inverse Document Frequency
- **N-gram Features**: Unigrams and bigrams for context capture
- **Vocabulary Optimization**: 5,000 most informative features
- **Sparse Matrix Representation**: Memory-efficient storage

### Performance Metrics
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Multinomial NB | ~0.85 | ~0.85 | ~0.87 | ~0.86 |
| Logistic Regression | ~0.88 | ~0.88 | ~0.90 | ~0.89 |
| Linear SVC (Tuned) | ~0.88 | ~0.88 | ~0.91 | ~0.89 |

## Repository Structure
```
text-classification/
├── Text Classification.ipynb    # Main Jupyter notebook
├── README.md                   # Project documentation
└── data/                       # Dataset (auto-downloaded)
```

## Getting Started

### Prerequisites
```bash
pip install kaggle matplotlib seaborn nltk scikit-learn pandas numpy wordcloud
```

### Quick Start
1. Clone or download the repository
2. Open `Text Classification.ipynb` in Jupyter Notebook
3. Run cells sequentially to:
   - Download and explore the dataset
   - Preprocess the text data
   - Train and evaluate all three models
   - Compare performance metrics

### Key Features
- **Automated Data Loading**: Direct Kaggle integration
- **Comprehensive EDA**: Distribution analysis and word clouds
- **Professional Preprocessing**: Enterprise-grade text cleaning
- **Model Comparison**: Side-by-side performance evaluation
- **Visualization**: Confusion matrices, ROC curves, and metric charts

## Technical Highlights

### Scalability Considerations
- **Memory Efficiency**: Sparse matrix implementation for TF-IDF
- **Computational Optimization**: Parallel processing in GridSearchCV
- **Production Ready**: Modular preprocessing pipeline

### Enterprise Features
- **Reproducible Results**: Fixed random seeds for consistency
- **Error Handling**: Robust preprocessing for various text formats
- **Performance Monitoring**: Comprehensive evaluation metrics
- **Documentation**: Extensive inline comments in Indonesian

## Results & Insights

The project demonstrates that:
- **Linear SVC** and **Logistic Regression** achieve superior performance (~88% accuracy)
- **TF-IDF with bigrams** effectively captures sentiment patterns
- **Balanced dataset** ensures reliable model evaluation
- **Preprocessing pipeline** significantly improves model performance

## Applications

This sentiment analysis system can be extended for:
- **Real-time Review Monitoring**: Live sentiment tracking
- **Multi-domain Classification**: Books, products, services
- **Aspect-based Sentiment**: Fine-grained opinion analysis
- **Cross-lingual Analysis**: Non-English review processing

## Future Enhancements
- Deep learning models (LSTM, BERT)
- Aspect-based sentiment analysis
- Real-time streaming data processing
- Multi-language support
- API deployment for production use
