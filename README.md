# 🚦 Traffic Prediction System

## 📌 Overview

The **Traffic Prediction System** is a machine learning-based project designed to predict traffic conditions such as **traffic volume and congestion level** using real-world factors like weather, road conditions, and location data.

This project helps in understanding traffic patterns and can be useful for **smart city planning, route optimization, and traffic management systems**.

---

## 🎯 Objectives

* Predict **traffic volume** based on input features
* Classify **congestion levels** (Low, Medium, High)
* Build an end-to-end ML pipeline from data preprocessing to deployment

---

## 🛠️ Tech Stack

* **Programming Language:** Python
* **Libraries:** Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib, Seaborn
* **Backend:** Flask
* **Tools:** Jupyter Notebook, VS Code

---

## 📊 Dataset

* Dataset used: *Bangalore Traffic Dataset*
* Features include:

  * Area Name
  * Road/Intersection Name
  * Weather Conditions
  * Roadwork & Construction Activity
  * Traffic Volume

---

## ⚙️ Project Workflow

1. **Data Collection & Cleaning**

   * Handled missing values
   * Encoded categorical variables

2. **Feature Engineering**

   * Selected relevant features for prediction
   * Applied scaling techniques

3. **Model Building**

   * Trained machine learning models for:

     * Traffic Volume Prediction
     * Congestion Classification

4. **Model Evaluation**

   * Evaluated using accuracy and performance metrics

5. **Deployment**

   * Built a simple web app using Flask
   * Users can input data and get predictions

---

## 🚀 How to Run the Project

### 1. Clone Repository

```bash
git clone https://github.com/your-username/traffic-prediction.git
cd traffic-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Training Notebook

```bash
Open train.ipynb and run all cells
```

### 4. Run Application

```bash
python app.py
```

---

## ⚠️ Note

Model files (`.pkl`) are not included in this repository.
👉 Run the training notebook to generate them.

---


