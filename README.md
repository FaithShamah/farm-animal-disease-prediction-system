# FAMA - Farm Animal Management App

This project is a Streamlit dashboard for animal disease screening using the trained model stored in `animal_disease_model.keras`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## What the app does

- Upload an animal image in JPG, JPEG, or PNG format.
- See the top disease prediction and confidence score.
- Review the top 3 model predictions.
- Get a simple next-step recommendation for farm use.

## Project structure

- `app.py` - Streamlit dashboard UI
- `utils/predictions.py` - Model loading and inference helpers
- `animal_disease_model.keras` - Saved trained model
- `assets/logo.jpg` - Brand logo used in the dashboard
