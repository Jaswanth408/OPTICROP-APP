# OptiCrop — Smart Agricultural Production Optimization Engine

A Flask web app that recommends the best crop for a plot of land based on
soil nutrients (N, P, K) and climate readings (temperature, humidity, pH,
rainfall), built following the project's Epic 1–5 workflow.

## Structure
```
opticrop/
├── app.py                     # Flask app (routes: /, /about, /findyourcrop)
├── generate_dataset.py        # Builds Crop_recommendation.csv (22 crops)
├── train_model.py             # Full ML pipeline: EDA, cleaning, K-Means, Logistic Regression
├── Crop_recommendation.csv    # Dataset (N,P,K,temperature,humidity,ph,rainfall,label)
├── requirements.txt
├── model/
│   ├── model.pkl              # Trained Logistic Regression classifier
│   ├── kmeans.pkl             # K-Means clustering model
│   └── feature_order.pkl      # Feature column order used at inference
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── about.html
│   └── findyourcrop.html
└── static/
    └── style.css
```

## Run it

```bash
pip install -r requirements.txt

# optional — regenerate dataset + retrain model
python generate_dataset.py
python train_model.py

# start the app
python app.py
```

Then open http://127.0.0.1:5000

## Notes
- `Crop_recommendation.csv` here is a synthetic dataset built to match the
  structure and typical agronomic ranges of the well-known Kaggle
  "Crop Recommendation" dataset referenced in the project brief (this
  environment has no internet access to download the original file).
  Swap in the real CSV and re-run `train_model.py` to use it instead —
  the column names (N, P, K, temperature, humidity, ph, rainfall, label)
  already match.
- The Logistic Regression model reaches ~98% accuracy on the held-out
  test split of the synthetic data.
