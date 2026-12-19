# House Price Prediction System

A beginner-friendly end-to-end machine-learning project that estimates residential property prices using the Housing dataset and a scikit-learn Linear Regression pipeline.

## Dataset

Use the 545-row, 13-column Housing dataset (target: `price`). Put your downloaded CSV in this folder and name it **`Housingdataset.csv`**. The expected input columns are `area`, `bedrooms`, `bathrooms`, `stories`, `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `parking`, `prefarea`, and `furnishingstatus`.

Dataset source: [Kaggle Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset). A public CSV mirror is [available here](https://github.com/MartinJessenne/Housing-Price-Prediction-Kaggle-Dataset/blob/main/Housing.csv).

## Run locally

```bash
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Training creates `house_model.pkl`. The Streamlit app loads that model and asks for the 12 property features. Keep the feature names consistent with the dataset.

## Google Colab

1. Upload `Housingdataset.csv` to the Colab session.
2. Upload `train_model.py` and run `!python train_model.py` (or paste its code into a cell).
3. Download `house_model.pkl` after training.
4. Upload `app.py` and `house_model.pkl` to a Streamlit hosting service or run the app in a suitable environment.

## Evaluation

The training script uses an 80/20 train-test split and prints MAE, RMSE, and R². Results are generated from the actual dataset when you run the script; no performance numbers are pre-filled.

## Limitations

This is an educational model trained on a small historical dataset. It is not a real-time market valuation tool and should not be used as the sole basis for a property purchase or sale.
