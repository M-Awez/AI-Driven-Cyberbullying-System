# 🛡️ AI-Driven Cyberbullying Detection System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-NLTK-008080?style=for-the-badge)
![Render](https://img.shields.io/badge/Render-46E3B7?style=for-the-badge&logo=render&logoColor=black)

An AI-powered web application that detects potential cyberbullying
in online messages using Natural Language Processing (NLP)
and Machine Learning.

The system helps identify harmful content and supports safer
online communication through automated text classification.

---

## 🌐 Live Demo

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Visit%20Application-success?style=for-the-badge&logo=render)](https://cyberbullying-detection-6l5a.onrender.com/)

🔗 **Application:** https://cyberbullying-detection-6l5a.onrender.com/

🔗 **GitHub Repository:** https://github.com/M-Awez/AI-Driven-Cyberbullying-System

---

## 📌 Project Overview

Cyberbullying is a growing concern across social media platforms
and online communities. Manually monitoring large volumes of
messages is challenging and time-consuming.

This project uses machine learning to analyze textual content
and identify potentially harmful messages.

The application combines text preprocessing, feature extraction,
machine learning classification, and a Flask-based web interface
to provide predictions in real time.

---

## 🎯 Project Objectives

- Detect potential cyberbullying in textual content.
- Automate harmful message identification.
- Support online content moderation.
- Reduce manual monitoring efforts.
- Provide a simple and accessible web interface.
- Support individual and bulk text analysis.

---

## 🚀 Key Features

- ✅ Real-time text classification
- ✅ Single message prediction
- ✅ Multiple message analysis
- ✅ CSV file-based batch prediction
- ✅ NLP-based text preprocessing
- ✅ TF-IDF feature extraction
- ✅ Logistic Regression classification
- ✅ Flask-based web application
- ✅ Cloud deployment using Render

---

## 🛠️ Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| NLTK | Natural language processing |
| Scikit-learn | Machine learning and evaluation |
| TF-IDF | Text feature extraction |
| Logistic Regression | Text classification |
| Pickle | Model serialization |
| Flask | Backend web development |
| HTML, CSS, JavaScript | Frontend development |
| Git & GitHub | Version control |
| Render | Cloud deployment |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[Text Preprocessing]
    B --> C[Tokenization]
    C --> D[Lemmatization]
    D --> E[TF-IDF Vectorization]
    E --> F[Logistic Regression Model]
    F --> G[Prediction]
    G --> H[Display Results]
```

---

## 📊 Dataset

**Dataset Name:** Cyberbullying Tweets Dataset

**File Name:** `cyberbullying_tweets.csv`

The dataset contains labeled tweets used to train and
evaluate the machine learning model.

It allows the model to learn textual patterns associated
with cyberbullying and normal online conversations.

### Dataset Processing

- Loading the dataset
- Inspecting the data
- Cleaning textual content
- Preparing input features and target labels
- Splitting training and testing data
- Extracting numerical features
- Training and evaluating the model

---

## 🧠 Machine Learning Pipeline

### 1. Data Collection

The dataset is loaded using Pandas for preprocessing,
analysis, and model development.

### 2. Text Preprocessing

Raw text is processed to reduce noise and improve
the consistency of the input data.

Preprocessing techniques include:

- Lowercase conversion
- Text cleaning
- Tokenization
- Punctuation removal
- Stopword removal
- Lemmatization

### 3. Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency)
converts textual information into numerical vectors
that machine learning algorithms can process.

It assigns importance to words based on their frequency
within a document and across the dataset.

### 4. Model Training

Logistic Regression is used to classify textual content
based on the extracted TF-IDF features.

### Why Logistic Regression?

- Efficient for text classification
- Works well with sparse TF-IDF features
- Computationally lightweight
- Fast training and prediction
- Suitable for web deployment

### 5. Model Evaluation

Classification performance can be evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 6. Model Serialization

The trained model is saved as:

```text
cyberbullying_model.pkl
```

This allows the Flask application to load the trained
model and generate predictions without retraining it
for every request.

### 7. Web Deployment

The trained model is integrated into a Flask application
and deployed on Render for public access.

---

## 📂 Project Structure

| File / Directory | Description |
|------------------|-------------|
| `templates/` | HTML templates for the web interface |
| `README.md` | Project documentation |
| `app.py` | Flask application and prediction routes |
| `cyberbullying_model.pkl` | Saved machine learning model |
| `cyberbullying_tweets.csv` | Training dataset |
| `model.py` | Model training and preprocessing |
| `nltk_setup.py` | NLTK resource configuration |
| `requirements.txt` | Required Python dependencies |

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/M-Awez/AI-Driven-Cyberbullying-System.git
```

### Step 2: Navigate to the Project Directory

```bash
cd AI-Driven-Cyberbullying-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Download NLTK Resources

```bash
python nltk_setup.py
```

### Step 7: Train the Model (Optional)

A trained model is already included in the repository.
Run the following command if you want to retrain it.

```bash
python model.py
```

### Step 8: Run the Application

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000/
```

---

## 💻 Example Predictions

The following examples illustrate the intended behavior
of the application.

| Input Text | Expected Classification |
|------------|-------------------------|
| You are an amazing person! | Non-Cyberbullying |
| Thank you for helping me. | Non-Cyberbullying |
| Nobody likes you. You are useless. | Cyberbullying |
| You should be ashamed of yourself. | Potential Cyberbullying |
| Have a wonderful day! | Non-Cyberbullying |

Actual predictions may vary depending on the trained model
and the context of the message.

---

## ☁️ Deployment

The application is deployed using Render.

| Component | Technology |
|-----------|------------|
| Hosting Platform | Render |
| Backend | Flask |
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Version Control | GitHub |

### Live Application

🌐 https://cyberbullying-detection-6l5a.onrender.com/

---

## 🌍 Real-World Applications

- Social media content moderation
- Online harassment detection
- Educational institution monitoring
- Online community management
- Comment moderation systems
- Digital safety platforms
- Customer interaction monitoring

---

## ⚠️ Limitations

- Sarcasm and indirect insults may be difficult to identify.
- Predictions depend on the quality of the training dataset.
- Context-dependent conversations may be misclassified.
- Unseen slang and spelling variations may affect accuracy.
- Flagged messages should be reviewed before moderation action.

---

## 🔮 Future Enhancements

- [ ] BERT-based text classification
- [ ] Multilingual cyberbullying detection
- [ ] Sentiment analysis integration
- [ ] Toxicity severity scoring
- [ ] Real-time social media monitoring
- [ ] Explainable AI integration
- [ ] Interactive analytics dashboard
- [ ] REST API integration
- [ ] User authentication
- [ ] Deep learning model comparison

---

## 📚 Skills Demonstrated

- Python Programming
- Machine Learning
- Natural Language Processing
- Text Classification
- Data Preprocessing
- Feature Engineering
- TF-IDF Vectorization
- Model Training and Evaluation
- Model Serialization
- Flask Development
- Cloud Deployment
- Git and GitHub

---

## 👨‍💻 Author

### Mohammed Awez

B.Tech Computer Science and Engineering Graduate | 2026

Passionate about Artificial Intelligence, Machine Learning,
Natural Language Processing, Generative AI, and building
practical AI-powered applications.

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mohammed-awez-/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/M-Awez)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-00C853?style=for-the-badge&logo=render&logoColor=white)](https://cyberbullying-detection-6l5a.onrender.com/)

- 💼 [LinkedIn Profile](https://www.linkedin.com/in/mohammed-awez-/)
- 🐙 [GitHub Profile](https://github.com/M-Awez)
- 🚀 [Live Project](https://cyberbullying-detection-6l5a.onrender.com/)

---

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a new feature branch.
3. Commit your changes.
4. Push your changes.
5. Open a pull request.

---

## ⭐ Support

If you find this project useful, consider giving it
a star on GitHub.

---

<div align="center">

### 🛡️ Building Safer Digital Communities Through AI

**Developed by Mohammed Awez**

</div>
