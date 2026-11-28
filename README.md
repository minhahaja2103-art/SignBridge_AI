# SignBridge_AI
Indian Sign Language Recognition using Machine Learning and Deep Learning
# SignBridge AI

## 1. Project Overview

SignBridge AI is a Machine Learning-based Indian Sign Language Recognition System developed using Python, TensorFlow, Keras and Streamlit.

The application recognizes Indian Sign Language alphabets and common words using computer vision and deep learning techniques. It provides an interactive platform for recognizing signs through images, camera input and videos.

## 2. Problem Statement

Communication between sign language users and people who do not understand sign language can be challenging.

SignBridge AI aims to reduce this communication gap through an AI-based sign language recognition application that identifies alphabets and commonly used words.

## 3. Project Objectives

- Recognize Indian Sign Language alphabets from A to Z.
- Identify commonly used sign language words.
- Support image-based recognition.
- Support video-based recognition.
- Provide camera-based recognition.
- Maintain recognition history using SQLite.
- Develop a user-friendly recognition platform.

## 4. Technologies Used

- Python
- Streamlit
- TensorFlow and Keras
- OpenCV
- MediaPipe
- MobileNetV2
- Convolutional Neural Network (CNN)
- Long Short-Term Memory (LSTM)
- NumPy
- Pandas
- SQLite
- Google Colab

## 5. Development Environment

- **Programming Language:** Python
- **Model Training Platform:** Google Colab (Web-based)
- **Local Development:** Python scripts executed using PowerShell
- **Machine Learning Framework:** TensorFlow and Keras
- **Application Development:** Streamlit
- **Database:** SQLite

Google Colab was accessed through a web browser for model training and experimentation. No separate desktop application was required.

Python scripts were also used for local development, model testing and application integration.

## 6. Machine Learning Models

### Alphabet Recognition

- **Algorithm:** Convolutional Neural Network (CNN)
- **Number of Classes:** 26
- **Classes:** A to Z
- **Model File:** `signbridge_model_improved.keras`

### Common Word Recognition

- **Algorithm:** Long Short-Term Memory (LSTM)
- **Feature Extraction:** MobileNetV2
- **Number of Classes:** 49
- **Model File:** `signbridge_lstm_49_v2.keras`

The alphabet recognition model classifies hand sign images, while the common word recognition model uses extracted frame features to recognize sign language words.

## 7. Main Features

- Alphabet recognition from uploaded images.
- Live camera-based alphabet recognition.
- Common word recognition.
- Uploaded video recognition.
- Live video recognition.
- Recognition history.
- SQLite database integration.
- User-friendly Streamlit interface.

*Note: Recognition performance may vary depending on camera quality, lighting conditions and hand positioning.*

## 8. Project Structure

```text
SignBridge_AI/
│
├── app.py
├── README.md
├── requirements.txt
├── signbridge_model_improved.keras
├── class_names.json
├── signbridge.db
│
├── modules/
│   ├── database.py
│   ├── sign_recognition.py
│   ├── word_recognition.py
│   ├── video_capture.py
│   └── extract_amrita_50_features.py
│
├── models/
│   ├── signbridge_lstm_49_v2.keras
│   ├── class_names_49_v2.npy
│   ├── hand_landmarker.task
│   └── pose_landmarker_lite.task
│
├── datasets/
│
└── assets/
    └── signbridge_background.png
```

*This is a simplified structure showing the main project files and folders.*

## 9. Installation

### Step 1: Clone the GitHub Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd SignBridge_AI
```

### Step 3: Install Required Dependencies

```bash
pip install -r requirements.txt
```

## 10. Run the Application

Execute the following command in the terminal:

```bash
streamlit run app.py
```

The application will open in the browser at:

```text
http://localhost:8501
```

## 11. Model Evaluation

Previously recorded test results:

| Model | Test Accuracy |
|---|---:|
| Alphabet Recognition (CNN) | 92.09% |
| Common Word Recognition (LSTM) | 81.03% |

These are previously recorded experimental results and should be verified against the final model evaluation before submission.

## 12. Future Enhancements

- Improve live camera recognition accuracy.
- Expand the sign language vocabulary.
- Improve recognition under different lighting conditions.
- Introduce sentence formation.
- Improve real-time recognition performance.
- Deploy the application online.

## 13. Conclusion

SignBridge AI demonstrates how machine learning, deep learning and computer vision can be applied to Indian Sign Language recognition.

The project combines CNN-based alphabet recognition and LSTM-based common word recognition to provide an interactive recognition platform.

It aims to support accessible communication and contribute to reducing communication barriers.

## 14. Project Information

- **Project Name:** SignBridge AI
- **Application:** Streamlit
- **Programming Language:** Python
- **Model Training Platform:** Google Colab
- **Database:** SQLite
- **GitHub Repository:** https://github.com/minhahaja2103-art/SignBridge_AI
- **Deployment URL:** https://signbridgeai-min.streamlit.app/
