# CardioBot Project Explanation

## Overview
CardioBot is a Django-based web application that uses machine learning to predict heart disease risk in patients. The system provides two different prediction models: one for doctors (using detailed clinical parameters) and one for patients (using simplified health assessment data).

---

## How the Application Runs

### 1. **Technology Stack**
- **Backend Framework**: Django 3.1.6 (Python web framework)
- **Database**: SQLite3 (development database)
- **Machine Learning**: scikit-learn (sklearn)
- **ML Libraries**: pandas, numpy, joblib (for model persistence)

### 2. **Architecture**
The application follows the Django MVC (Model-View-Template) pattern:
- **Models** (`health/models.py`): Define database schema (Patient, Doctor, Search_Data, Feedback, etc.)
- **Views** (`health/views.py`): Handle business logic, model predictions, and request processing
- **Templates** (`health/templates/`): HTML templates for the user interface
- **Static Files**: CSS, JavaScript, images stored in `health/static/`

### 3. **Running the Application**
```bash
# Activate virtual environment (if using)
myproject_env\Scripts\activate

# Run migrations
python manage.py migrate

# Start the development server
python manage.py runserver
```

The application will be available at `http://127.0.0.1:8000/`

---

## Machine Learning Models

The system uses **TWO separate prediction models**:

### **Model 1: Heart Disease Model (for Doctors)**
- **Purpose**: Predicts heart disease using detailed clinical parameters
- **Dataset**: `media/heart.csv` (1025 samples, 13 features)
- **Algorithm**: **Logistic Regression** with StandardScaler
- **Features Used (13)**:
  1. age
  2. sex (gender)
  3. cp (chest pain type)
  4. trestbps (resting blood pressure)
  5. chol (cholesterol)
  6. fbs (fasting blood sugar)
  7. restecg (resting ECG)
  8. thalach (maximum heart rate)
  9. exang (exercise induced angina)
  10. oldpeak (ST depression)
  11. slope (slope of peak exercise ST segment)
  12. ca (number of major vessels)
  13. thal (thalassemia)

- **Model Files**:
  - `heart_model.pkl` - Saved trained model
  - `heart_model_scaler.pkl` - Feature scaler
  - `heart_model_acc.txt` - Model accuracy metrics

### **Model 2: Patient Health Model (for Patients)**
- **Purpose**: Predicts overall health status (Healthy/Unhealthy) using lifestyle and basic health data
- **Dataset**: `media/medical_dataset.csv`
- **Algorithm**: **Logistic Regression** with StandardScaler
- **Features Used (19)**:
  1. Age
  2. Gender (0=Male, 1=Female)
  3. Height
  4. Weight
  5. BMI
  6. Smoke (smoking status)
  7. Time_of_Smoking
  8. Frequency_of_smoking
  9. High_Blood_Pressure
  10. Diabetes
  11. High_Cholesterol
  12. Family_History
  13. Chest_Pain
  14. Chest_Pain_Severity
  15. Short_Breath
  16. Short_Breath_Duration
  17. Exercise
  18. Fatty_Food (diet habits)
  19. Stress

- **Model Files**:
  - `patient_model.pkl` - Saved trained model (contains model + scaler dictionary)
  - `patient_model_metrics.json` - Model metrics including accuracy (currently ~71%)

---

## Training Process

### How Models Are Trained

#### **Heart Disease Model Training** (`retrain_heart_model()` function in `health/views.py`):

1. **Data Loading**: Loads `media/heart.csv`
2. **Data Preprocessing**:
   - Selects 13 features + target column
   - Validates required columns exist
3. **Train-Test Split**: 80% training, 20% testing (stratified, random_state=42)
4. **Feature Scaling**: Uses StandardScaler to normalize features
5. **Model Training**: 
   - Logistic Regression with:
     - `max_iter=1000`
     - `class_weight='balanced'` (to handle class imbalance)
     - `random_state=42`
6. **Evaluation**: Calculates accuracy, confusion matrix, classification report
7. **Model Saving**: Saves model and scaler to `.pkl` files using joblib

#### **Patient Model Training** (`train_patient_model()` function):

1. **Data Loading**: Loads `media/medical_dataset.csv`
2. **Data Preprocessing**: 
   - Drops 'Result' column to get features
   - All other columns become features (19 features)
3. **Train-Test Split**: 80% training, 20% testing (random_state=42)
4. **Feature Scaling**: Uses StandardScaler
5. **Model Training**: 
   - Logistic Regression with `max_iter=1000`
6. **Evaluation**: Calculates accuracy (~71%), confusion matrix, F1 scores
7. **Model Saving**: 
   - Saves model + scaler as dictionary to `patient_model.pkl`
   - Saves metrics to `patient_model_metrics.json`

### Training Commands

You can retrain models using Django management command:
```bash
# Retrain both models
python manage.py retrain_models

# Retrain only heart disease model
python manage.py retrain_models --heart-only

# Retrain only patient model
python manage.py retrain_models --patient-only
```

Or run standalone training script:
```bash
python train_patient_model.py
```

---

## Algorithms Used

### **Primary Algorithm: Logistic Regression**

Both models use **Logistic Regression**, which is a linear classification algorithm that:

1. **How it works**:
   - Uses the logistic (sigmoid) function to map predictions to probabilities between 0 and 1
   - Applies linear combination of features: `probability = 1 / (1 + e^(-z))` where `z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b`
   - Returns binary classification (0 = Healthy/No disease, 1 = Unhealthy/Disease)

2. **Why Logistic Regression?**:
   - Fast training and prediction
   - Good for binary classification problems
   - Provides probability outputs (not just class labels)
   - Interpretable (coefficients show feature importance)
   - Works well with normalized/scaled features

3. **Preprocessing**:
   - **StandardScaler**: Standardizes features (mean=0, std=1) to ensure all features are on the same scale

---

## What the Application Does

### **Main Functionality**:

1. **User Management**:
   - Three user types: Admin, Doctor, Patient
   - Registration and login system
   - Role-based access control

2. **Health Predictions**:
   - **For Patients**: Simple form with lifestyle and basic health questions → Predicts Healthy/Unhealthy
   - **For Doctors**: Detailed clinical form with medical parameters → Predicts heart disease presence

3. **Prediction Features**:
   - Binary classification output (0=Healthy, 1=Unhealthy/Disease)
   - Probability scores for each class (confidence percentage)
   - Feature impact analysis (shows which factors contributed most to the prediction)
   - Prediction accuracy display

4. **Prediction History**:
   - Saves all predictions to database
   - Users can view their prediction history
   - Doctors can view predictions they made for patients

5. **Additional Features**:
   - Profile management
   - Feedback system
   - Admin dashboard
   - Doctor-patient assignment system

### **Prediction Flow**:

1. User fills out health assessment form (different forms for patients vs doctors)
2. Form data is collected and formatted into feature array
3. Model loads from saved `.pkl` file (or retrains if missing)
4. Features are scaled using saved scaler
5. Model makes prediction and returns:
   - Predicted class (0 or 1)
   - Probability scores for both classes
   - Feature impacts (contribution of each feature to prediction)
6. Results are displayed to user and saved to database

---

## Model Performance

### **Patient Model**:
- **Accuracy**: ~71% (70.93% according to metrics)
- **Classes**: 0 = Healthy, 1 = Unhealthy
- **Confusion Matrix** (from training):
  - True Negatives: 1381
  - False Positives: 618
  - False Negatives: 545
  - True Positives: 1456

### **Heart Disease Model**:
- **Accuracy**: Varies (not explicitly shown in code, but notebook shows ~80%)
- **Classes**: 0 = No heart disease, 1 = Heart disease

---

## File Structure Summary

```
CardioBot-main/
├── health/                    # Main Django app
│   ├── models.py             # Database models
│   ├── views.py              # Business logic, ML functions, predictions
│   ├── urls.py               # URL routing
│   ├── templates/            # HTML templates
│   └── management/commands/  # Django management commands
│       └── retrain_models.py # Model retraining command
├── Machine_Learning/          # Jupyter notebooks for model development
│   ├── Heart prediction.ipynb
│   └── Patient_Prediction.ipynb
├── media/                     # Uploaded files and datasets
│   ├── heart.csv             # Heart disease dataset
│   └── medical_dataset.csv   # Patient health dataset
├── heart_model.pkl           # Trained heart disease model
├── heart_model_scaler.pkl    # Heart model scaler
├── patient_model.pkl         # Trained patient model (contains model + scaler)
├── patient_model_metrics.json # Patient model metrics
├── train_patient_model.py    # Standalone training script
├── manage.py                 # Django management script
└── health_desease/           # Django project settings
    └── settings.py           # Django configuration
```

---

## Key Takeaways

1. **Two Separate Models**: One for doctors (detailed clinical data) and one for patients (lifestyle data)
2. **Algorithm**: Logistic Regression for both (simple, fast, interpretable)
3. **Preprocessing**: StandardScaler for feature normalization
4. **Model Persistence**: Uses joblib to save/load trained models
5. **Django Web Framework**: Handles user interface, authentication, and data management
6. **Binary Classification**: Both models predict Healthy (0) vs Unhealthy/Disease (1)
7. **Probability Outputs**: Models provide confidence scores, not just binary predictions

