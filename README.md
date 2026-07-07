# 🌱 Smart Farming Using Machine Learning

## Project Overview

Smart Farming is a Machine Learning project developed to help small-scale farmers make informed decisions about crop selection and fertilizer usage. The system analyzes soil nutrients and environmental conditions to recommend the most suitable crop and the appropriate fertilizer.

The project replaces traditional guesswork with a data-driven approach, helping improve crop yield, reduce fertilizer waste, lower farming costs, and promote sustainable agriculture.

---

## Objectives

* Predict the most suitable crop based on soil and weather conditions.
* Recommend an appropriate fertilizer for the predicted crop.
* Perform data preprocessing by handling missing values and duplicate records.
* Visualize agricultural data using different plots and charts.
* Train and evaluate a Machine Learning model for crop prediction.

---

## Technologies Used

* Python
* Google Colab
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

---

## Dataset Features

The dataset contains the following attributes:

| Feature     | Description                |
| ----------- | -------------------------- |
| Nitrogen    | Nitrogen content in soil   |
| Phosphorus  | Phosphorus content in soil |
| Potassium   | Potassium content in soil  |
| Temperature | Temperature (°C)           |
| Humidity    | Relative humidity (%)      |
| pH          | Soil pH value              |
| Rainfall    | Rainfall (mm)              |
| Crop        | Recommended crop (Target)  |
| Fertilizer  | Recommended fertilizer     |

---

## Data Preprocessing

The following preprocessing steps were performed:

* Loaded the agricultural dataset.
* Checked the dataset structure and information.
* Identified missing values.
* Filled missing numerical values using the mean.
* Filled missing categorical values using the mode.
* Removed duplicate records.
* Generated statistical summaries of the dataset.

---

## Data Visualization

The project includes several visualizations to better understand the data:

* Histograms
* Bar Charts
* Pie Charts
* Scatter Plots
* Box Plot
* Line Plot
* Correlation Heatmap

These visualizations help analyze feature distributions, crop frequency, fertilizer usage, and relationships among variables.

---

## Machine Learning Model

The project uses the **Random Forest Classifier** for crop prediction.

### Workflow

1. Load the dataset.
2. Clean the dataset.
3. Encode categorical values.
4. Split the dataset into training and testing sets.
5. Train the Random Forest model.
6. Evaluate the model using:

   * Accuracy Score
   * Classification Report
   * Confusion Matrix
7. Predict the recommended crop and fertilizer using user input.

---

## Input Parameters

The user provides:

* Nitrogen
* Phosphorus
* Potassium
* Temperature
* Humidity
* pH
* Rainfall

---

## Output

The system predicts:

* Recommended Crop
* Recommended Fertilizer

---

## Project Workflow

```text
Dataset
    │
    ▼
Data Cleaning
    │
    ▼
Missing Value Handling
    │
    ▼
Duplicate Removal
    │
    ▼
Data Visualization
    │
    ▼
Feature Encoding
    │
    ▼
Train-Test Split
    │
    ▼
Random Forest Model
    │
    ▼
Model Evaluation
    │
    ▼
Crop Prediction
    │
    ▼
Fertilizer Recommendation
```

---

## Applications

* Smart Agriculture
* Precision Farming
* Crop Recommendation Systems
* Agricultural Decision Support
* Farm Management

---

## Future Enhancements

* Develop a web application using Flask or Django.
* Integrate real-time weather data through APIs.
* Add multilingual support for farmers.
* Include disease prediction and pest detection.
* Deploy the model on cloud platforms for public access.

---

## Folder Structure

```text
Smart-Farming-Project/
│
├── Smart_Farming_Project.ipynb
├── Smart_Farming_Project.py
├── Smart_Farming_Realistic_1020.xlsx
├── README.md
├── requirements.txt
└── images/


Name:kavya sree 

**Project:** Smart Farming Using Machine Learning

**Purpose:** Internship Project

---

## License

This project is intended for educational and internship purposes. You are free to modify and extend it for learning and research.
