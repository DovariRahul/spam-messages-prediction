# 📧 Spam Messages Classifier

A machine learning project to classify SMS messages as spam or ham (legitimate) using Natural Language Processing (NLP) and machine learning techniques.

---

## 📋 Project Overview

This project implements a **Spam Message Classification System** that uses the Multinomial Naive Bayes algorithm to distinguish between spam and legitimate SMS messages. The pipeline includes data preprocessing, feature extraction, model training, and evaluation.

### Key Features:
- ✅ Text preprocessing with NLTK (stemming, stopword removal)
- ✅ TF-IDF feature extraction from text messages
- ✅ Multinomial Naive Bayes classification model
- ✅ Comprehensive exploratory data analysis (EDA)
- ✅ Model serialization and persistence

---

## 📁 Project Structure

```
spam-messages/
├── data/
│   └── spam.csv                 # Dataset with labeled messages (spam/ham)
├── notebooks/
│   └── EDA.ipynb               # Exploratory Data Analysis notebook
├── src/
│   ├── __init__.py             # Package initialization
│   ├── preprocess.py           # Text preprocessing functions
│   ├── features.py             # Feature extraction (TF-IDF)
│   ├── model.py                # Model training and evaluation
│   └── utils.py                # Utility functions
├── README.md                   # Project documentation
└── requirements.txt            # Python dependencies (to be created)
```

---

## 🔍 Understanding the Project

### Dataset
- **File**: `data/spam.csv`
- **Format**: CSV with 2 columns
  - `Category`: Label (ham or spam)
  - `Message`: Text message content
- **Classes**: 
  - **Ham**: Legitimate messages (non-spam)
  - **Spam**: Unsolicited promotional or phishing messages

### Pipeline Overview

```
Raw Data (spam.csv)
       ↓
[1] PREPROCESSING (preprocess.py)
    - Lowercase conversion
    - Remove numbers
    - Remove punctuation
    - Remove stopwords
    - Stemming
       ↓
[2] FEATURE EXTRACTION (features.py)
    - TF-IDF Vectorization
    - Max 3000 features
       ↓
[3] MODEL TRAINING (model.py)
    - Algorithm: Multinomial Naive Bayes
    - Train/Test Split: 80/20
       ↓
[4] EVALUATION
    - Accuracy Score
    - Classification Report
    - Precision, Recall, F1-Score
       ↓
Trained Model (saved as pickle file)
```

### Module Functions

#### `preprocess.py`
- `clean_text(msg)`: Cleans and preprocesses individual messages by lowercasing, removing numbers/punctuation, removing stopwords, and applying stemming.

#### `features.py`
- `extract_features(texts, max_features=3000)`: Converts text messages to TF-IDF numerical features
- `transform_features(texts, vectorizer)`: Transforms new texts using the fitted vectorizer

#### `model.py`
- `train_model(X_train, y_train)`: Trains the Multinomial Naive Bayes classifier
- `evaluate_model(model, X_test, y_test)`: Evaluates model and prints metrics
- `save_model(model, vectorizer, path)`: Persists model and vectorizer to a pickle file
- `load_model(path)`: Loads a saved model and vectorizer

#### `EDA.ipynb`
Interactive Jupyter notebook containing:
- Dataset loading and exploration
- Class distribution analysis
- Message length statistics
- Text preprocessing examples
- Train/test data splitting
- Word cloud visualization for spam messages

---

## 🚀 Getting Started

### Prerequisites
- Python 3.7+ installed
- pip package manager

### Installation

1. **Navigate to project directory**:
   ```bash
   cd d:\spam-messages
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   **Required packages**:
   - pandas
   - numpy
   - scikit-learn
   - nltk
   - matplotlib
   - seaborn
   - wordcloud

---

## 📊 Working Process

### Step 1: Exploratory Data Analysis (EDA)
Run the Jupyter notebook to understand the dataset:

```bash
jupyter notebook notebooks/EDA.ipynb
```

This will show:
- Dataset statistics and class distribution
- Message length analysis
- Text preprocessing samples
- Word clouds for spam messages

### Step 2: Data Preprocessing
The `preprocess.py` module cleans raw messages:
- Converts to lowercase
- Removes numbers and special characters
- Removes common English stopwords
- Applies Porter Stemming for word normalization

### Step 3: Feature Extraction
The `features.py` module converts cleaned text to numerical features using TF-IDF:
- Creates a feature matrix from text messages
- Uses maximum 3000 features for efficiency
- Captures word importance across the dataset

### Step 4: Model Training
The `model.py` module trains the classifier:
- Splits data into training (80%) and testing (20%) sets
- Trains Multinomial Naive Bayes model
- Evaluates performance using accuracy and classification metrics

### Step 5: Model Evaluation
Assessment includes:
- **Accuracy**: Overall correctness
- **Precision**: True positives among predicted positives
- **Recall**: True positives among actual positives
- **F1-Score**: Harmonic mean of precision and recall

### Step 6: Model Persistence
Save trained model and vectorizer for later use:
- Models are serialized using pickle
- Can be loaded for predictions on new messages

---

## 💻 Running Commands

### 1. **Run Exploratory Data Analysis**
```bash
jupyter notebook notebooks/EDA.ipynb
```
Opens an interactive notebook to explore and visualize the dataset.

### 2. **Run the Full Training Pipeline**
Create a training script (e.g., `train.py`) in the project root:
```python
import pandas as pd
from src.preprocess import clean_text
from src.features import extract_features
from src.model import train_model, evaluate_model, save_model
from sklearn.model_selection import train_test_split

# Load data
df = pd.read_csv('data/spam.csv', encoding='latin-1')
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# Preprocess
df['clean_message'] = df['message'].apply(clean_text)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_message'], df['label_num'], test_size=0.2, random_state=42
)

# Extract features
X_train_features, vectorizer = extract_features(X_train)
X_test_features = vectorizer.transform(X_test)

# Train model
model = train_model(X_train_features, y_train)

# Evaluate
evaluate_model(model, X_test_features, y_test)

# Save model
save_model(model, vectorizer, 'spam_classifier.pkl')
print("Model saved successfully!")
```

Then run:
```bash
python train.py
```

### 3. **Make Predictions on New Messages**
Create a prediction script (e.g., `predict.py`):
```python
from src.preprocess import clean_text
from src.model import load_model

# Load model
model, vectorizer = load_model('spam_classifier.pkl')

# Test with new messages
test_messages = [
    "You've won a prize! Click here to claim.",
    "Hi, how are you doing today?"
]

for msg in test_messages:
    cleaned = clean_text(msg)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    label = "SPAM" if prediction == 1 else "HAM"
    print(f"Message: {msg}")
    print(f"Prediction: {label}\n")
```

Then run:
```bash
python predict.py
```

### 4. **Install Dependencies from Requirements**
```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud jupyter
```

Or create a `requirements.txt`:
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
nltk>=3.6.0
matplotlib>=3.4.0
seaborn>=0.11.0
wordcloud>=1.8.0
jupyter>=1.0.0
```

Then install:
```bash
pip install -r requirements.txt
```

---

## 📈 Expected Results

- **Model Accuracy**: ~97-98% on test data
- **Training Time**: < 1 second
- **Model Size**: < 1 MB (after serialization)

---

## 🛠️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| **Python 3** | Programming language |
| **Pandas** | Data manipulation and analysis |
| **NumPy** | Numerical computing |
| **scikit-learn** | Machine learning library |
| **NLTK** | Natural Language Processing |
| **Matplotlib/Seaborn** | Data visualization |
| **Jupyter** | Interactive development |
| **WordCloud** | Text visualization |

---

## 📝 Notes

- The dataset is preprocessed before training (lowercase, stemming, stopword removal)
- Multinomial Naive Bayes is ideal for text classification tasks
- TF-IDF captures the importance of words relative to the entire corpus
- The model can be easily retrained or updated with new data
- For production use, consider implementing cross-validation and hyperparameter tuning

---

## 🤝 Contributing

To improve this project:
1. Try alternative models (SVM, Random Forest, Neural Networks)
2. Implement grid search for hyperparameter optimization
3. Add cross-validation for more robust evaluation
4. Build a web interface for real-time predictions

---

## 📄 License

This project is open source and available for educational purposes.

---

**Happy Spam Filtering! 🎯**
