# Early Detection of Mental Health Disorders in Women Using Predictive Modeling Techniques

## Overview
This project analyzes the Mental Health in Tech Survey Dataset to detect mental health disorders in women using predictive modeling and a custom deep learning pipeline. It includes data preprocessing, exploratory data analysis, feature selection using Vision-Strike Evolutionary Optimization (VSEO), feature engineering, and evaluation with the PsySeR-Net model.

## Abstract
The study begins with data collection using the Mental Health in Tech Survey Dataset, where only female participants are filtered and relevant psychological, behavioral, and socio-demographic attributes are selected. In the preprocessing stage, missing values are handled using mode imputation, noisy records are removed, categorical variables are transformed through one-hot encoding, and numerical features are normalized using Min-Max scaling to ensure consistency.

Exploratory Data Analysis is then performed using correlation heatmaps and distribution plots to identify patterns such as age-related disorder trends and the impact of workplace stress on mental health severity. Feature selection is carried out using the proposed Vision-Strike Evolutionary Optimization, which combines exploration and exploitation behaviors inspired by giraffe and eagle strategies, along with correlation-based selection and Recursive Feature Elimination to identify key features.

Feature engineering introduces stress index and behavioral risk scores to enhance predictive capability. Finally, the PsySeR-Net model performs both binary and multi-class classification, followed by evaluation using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix for performance validation.

## Key Contributions
- Collected and prepared the Mental Health in Tech Survey Dataset by filtering female participants and selecting important psychological, behavioral, and socio-demographic features.
- Performed data preprocessing by handling missing values using mode imputation, removing noisy data, encoding categorical variables with one-hot encoding, and normalizing features using Min-Max scaling.
- Conducted Exploratory Data Analysis (EDA) using correlation heatmaps and distribution plots to identify patterns such as the effect of age and workplace stress on mental health conditions.
- Developed a novel feature selection method, Vision-Strike Evolutionary Optimization, combining wide exploration and focused exploitation strategies along with correlation-based selection and Recursive Feature Elimination to select key features.
- Enhanced data representation through feature engineering by creating stress index and behavioral risk scores, and applied the PsySeR-Net deep learning model for early detection.
- Evaluated the proposed model using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix, demonstrating improved performance compared to existing methods.

## Problem Statement
Current approaches for mental health prediction often lack accuracy in early-stage detection, especially in women. Many models rely on limited features and traditional techniques, which fail to capture complex behavioral and psychological patterns. Existing methods do not efficiently handle noisy data or feature relevance, leading to poor generalization. This study aims to develop a robust framework that can select important features, process diverse data types, and perform early detection.

## Motivation
Mental health disorders among women are increasing due to stress, work pressure, and social challenges, yet early detection remains limited. Many women delay seeking help because symptoms are often unnoticed or misunderstood in the early stages. Existing systems mainly focus on general prediction and fail to provide timely risk identification. With the availability of large-scale datasets such as the Mental Health in Tech Survey Dataset, there is an opportunity to develop intelligent models that can identify hidden patterns. This study is motivated to design an accurate and adaptive system that supports early detection and improves mental health awareness and intervention strategies.

## Workflow
1. Data Collection
2. Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Feature Engineering
6. Early Detection
7. Model Evaluation

## Repository Structure
- `Main.py` - Main script executing the full pipeline.
- `utils.py` - Helper functions for EDA, metrics loading, evaluation plots, and comparison plots.
- `Dataset/survey.csv` - Input dataset containing the Mental Health in Tech Survey.
- `Output/` - Output folder for charts, figures, and metrics files.
- `README.md` - Project description and run instructions.
- `requirements.txt` - Python package dependencies.

## How to Run
1. Install Python 3.10 or later.
2. Install dependencies:
```bash
python -m pip install -r requirements.txt
```
3. Run the main script:
```bash
python Main.py
```
4. Review generated figures and output files in the `Output/` folder.

## Notes
- Ensure `Dataset/survey.csv` exists before running.
- The project reads configuration values from `Output/metrics`.
- The `Output` folder is used to save generated plots and evaluation results.

## Dataset
Mental Health in Tech Survey Dataset: http://kaggle.com/datasets/osmi/mental-health-in-tech-survey
