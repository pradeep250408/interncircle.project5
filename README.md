# interncircle.project5
# Titanic Survival Predictor App (`interncircle.project5`)

A web application that deploys the trained **Titanic survival classification model** (`titanic_model.pkl`) from **Project 04**, allowing users to input passenger details and get instant survival predictions.

## Repository Structure

| File | Description |
|---|---|
| `app.py` | Web application script that loads the model and handles user inputs and predictions. |
| `titanic_model.pkl` | Exported Decision Tree model trained on the Titanic dataset (from `interncircle.project4`). |
| `interncircle_project5.ipynb` | Google Colab notebook used for development, testing, or deployment steps. |
| `requirements.txt` | Python dependencies required to run the app. |
| `README.md` | Project documentation. |

## Features

- Interactive input form for passenger details (class, sex, age, siblings/spouses, parents/children, fare).
- Loads the pre-trained `titanic_model.pkl` model for real-time survival prediction.
- Ready for local execution or cloud deployment (e.g., Streamlit Community Cloud).

## Tech Stack

- **Python**
- **Scikit-learn & Joblib** (model loading and inference)
- **Streamlit / Flask** *(keep whichever framework `app.py` uses)*
- **Google Colab** (notebook environment)

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone [https://github.com/pradeep250408/interncircle.project5.git](https://github.com/pradeep250408/interncircle.project5.git)
   cd interncircle.project5
