# 🩺 Diabetes Prediction System

A machine learning-based web application that predicts the risk of diabetes using patient medical data.

## Features

- **Gender-wise Questions**: Different input fields based on patient gender
- **User-friendly Interface**: Built with Streamlit for easy interaction
- **Machine Learning Model**: RandomForestClassifier trained on diabetes dataset
- **Accurate Predictions**: 73.38% test accuracy
- **Medical Metrics**: Analyzes glucose, BMI, blood pressure, insulin, and other health indicators

## Dataset

The model is trained on the Pima Indians Diabetes Dataset with 768 records and 8 medical features:
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age

## Project Structure

```
├── app.py                    # Main Streamlit application
├── train.py                  # Model training script
├── diabetes.csv             # Dataset
├── diabetes_model.pkl       # Trained ML model
├── scaler.pkl              # Feature scaler
└── requirements.txt        # Project dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Nihal067/Diabetes_Prediction_System.git
cd Diabetes_Prediction_System
```

2. Create a virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Model Performance

- **Training Accuracy**: 92.67%
- **Testing Accuracy**: 73.38%
- **Precision**: 63.83%
- **Recall**: 55.56%
- **F1-Score**: 59.41%

## Feature Importance

1. Glucose (32.77%)
2. BMI (17.34%)
3. Age (11.23%)
4. Diabetes Pedigree Function (10.82%)

## Technologies Used

- Python 3.10
- Streamlit - Web framework
- Scikit-learn - Machine learning
- Pandas & NumPy - Data processing

## License

MIT License

## Author

Nihal067
