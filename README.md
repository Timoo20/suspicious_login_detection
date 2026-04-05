# Suspicious Login Detection

## Overview

This project is an **AI-powered login anomaly detection system**.  
It analyzes login sessions and classifies them as either **Normal** or **Attack** using a machine learning model.  

The project is fully integrated with **MLflow**, enabling experiment tracking, model versioning, and easy deployment.

---

## Features

- Supervised Machine Learning using **Random Forest Classifier**  
- Tracks experiments with **MLflow**  
- Logs parameters, metrics, dataset, and trained models  
- Example predictions for new login sessions  
- Ready for deployment as a microservice/API  

---

## Dataset

The dataset is stored in `data/user_behavior_data.csv` and includes the following columns:

| Column           | Description                                |
|------------------|--------------------------------------------|
| login_attempts   | Number of login attempts                   |
| session_duration | Duration of the session in seconds         |
| pages_accessed   | Number of pages accessed in the session   |
| failed_logins    | Number of failed login attempts           |
| label            | Target variable: 0 = Normal, 1 = Attack  |

> You can replace this dataset with real log data for more advanced detection.

---

## Installation

1. Clone the repository:

```bash
git clone <your-github-url>
cd suspicious_login_detection
## Setup and Usage

### 1. Create and Activate Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / Mac
source venv/bin/activate
