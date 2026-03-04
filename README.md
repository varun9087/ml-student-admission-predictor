# ML Student Admission Predictor

## Overview

ML Student Admission Predictor is a machine learning application that estimates the probability of university admission based on a student's academic profile. The system uses a supervised machine learning model trained on a graduate admissions dataset to evaluate the likelihood of acceptance.

The model analyzes several academic factors including GRE score, TOEFL score, university rating, statement of purpose strength, letter of recommendation strength, CGPA, and research experience. By processing these features, the system provides a prediction indicating the probability of admission.

This project demonstrates a complete end-to-end machine learning workflow including data analysis, preprocessing, model training, evaluation, and deployment through a web interface.

---

## Features

* Predicts university admission probability based on academic credentials
* Interactive web interface built using Streamlit
* Logistic Regression model implemented using Scikit-Learn
* Feature scaling for improved model performance
* Exploratory data analysis using visualization tools
* Modular project structure for maintainability and scalability

---

## Project Structure

```
student-ml-system
│
├── app.py
├── data
│   └── admission_data.csv
│
├── models
│   └── model.pkl
│
├── notebooks
│   └── analysis.ipynb
│
├── src
│   ├── preprocess.py
│   ├── train_model.py
│   └── evaluate.py
│
├── requirements.txt
└── README.md
```

---

## Technologies Used

* Python
* Scikit-Learn
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Streamlit

---

## Machine Learning Workflow

1. Data collection and preprocessing
2. Exploratory data analysis and visualization
3. Feature selection and scaling
4. Model training using Logistic Regression
5. Model evaluation using classification metrics
6. Model deployment through a Streamlit web interface

---

## Installation

Clone the repository:

```
git clone https://github.com/yourusername/ml-student-admission-predictor.git
cd ml-student-admission-predictor
```

Create and activate a virtual environment:

```
python -m venv venv
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

## Training the Model

Run the training script:

```
python src/train_model.py
```

This will train the machine learning model and save it inside the models directory.

---

## Running the Application

Start the Streamlit application:

```
python -m streamlit run app.py
```

The web interface will open in your browser at:

```
http://localhost:8501
```

Users can enter academic details and receive an estimated admission probability.

---

## Future Improvements

* Implementation of additional machine learning models
* Model comparison and hyperparameter tuning
* Deployment using Docker and cloud platforms
* Integration of REST APIs for production usage

---

## License

This project is open source and available for educational and research purposes.
