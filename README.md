# 🐾 Animal Species Recognition Using Deep Learning

A deep learning-based image classification application that identifies 10 different animal species using **MobileNetV2 Transfer Learning** and TensorFlow/Keras.

## 🚀 Live Demo

**Try the Animal Species Recognition application here:**

👉 https://animal-species-recognition-cm3bnspnd3kncuwebj5scf.streamlit.app/

Upload an animal photograph and see the model predict its species with a confidence score and top 3 predictions.
## 🚀 Live Demo

**Try the application here:**

👉 [Animal Species Recognition – Live Application](https://animal-species-recognition-gnqlffwaok5v3bwrydvrbm.streamlit.app/)

Upload an animal photograph and let the trained model predict its species!

## 🎯 Project Overview

The objective of this project is to develop a deep learning model capable of recognizing and classifying animal images into 10 different categories.

The application uses a pretrained MobileNetV2 model with transfer learning and provides an interactive web interface built using Streamlit.

## 🐶 Animal Categories

The model recognizes the following 10 animal categories:

1. Dog
2. Horse
3. Elephant
4. Butterfly
5. Chicken
6. Cat
7. Cow
8. Sheep
9. Spider
10. Squirrel

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** TensorFlow and Keras
- **Model Architecture:** MobileNetV2
- **Technique:** Transfer Learning
- **Image Processing:** NumPy and Pillow
- **Development Environment:** Google Colab
- **Web Application:** Streamlit
- **Code Hosting:** GitHub
- **Deployment:** Streamlit Community Cloud

## 📊 Dataset

- Total images: 26,179
- Number of classes: 10
- Training set: 70% (18,325 images)
- Validation set: 15% (3,927 images)
- Testing set: 15% (3,927 images)
- Image size: 224 × 224 pixels

## 🧠 Model Performance

The trained MobileNetV2 model achieved:

**Test Accuracy: 96.38%**

The model was evaluated using test accuracy, loss, precision, recall, and F1-score.

## ⚙️ Application Features

- Upload animal images in JPG, JPEG, PNG, WEBP, and BMP formats.
- Automatically preprocess uploaded images.
- Predict the animal species using the trained model.
- Display the prediction confidence score.
- Show the top three predicted animal categories.

## 🔄 Project Workflow

1. Dataset collection and preparation.
2. Image preprocessing and augmentation.
3. Dataset splitting into training, validation, and testing sets.
4. MobileNetV2 transfer learning implementation.
5. Model training and evaluation.
6. Streamlit web application development.
7. Deployment using Streamlit Community Cloud.

## 📁 Project Structure

```text
animal-species-recognition/
│
├── app.py
├── best_animal_model.keras
├── class_names.json
├── requirements.txt
└── README.md
```

## ▶️ Run Locally

Clone the repository:

```bash
git clone https://github.com/YashaswiniDurga/animal-species-recognition.git
```

Navigate to the project folder:

```bash
cd animal-species-recognition
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 🌐 Deployment

The application is deployed using Streamlit Community Cloud and can be accessed through the live demo link provided above.

## 👩‍💻 Author

**Yashaswini Durga**

Computer Science and Engineering

GitHub: [YashaswiniDurga](https://github.com/YashaswiniDurga)
