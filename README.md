# Customer Churn Prediction with a Neural Network

A Keras neural network that predicts whether a bank customer will leave, with a Streamlit app to try it.

**Data:** the public Kaggle Churn Modelling dataset, 10,000 bank customers (included).

## Result

About **86% accuracy** on a 20% test set. Always answering "stays" would give about 80%.

## How it works

1. Encode gender and country, then scale all features
2. Train a network with two hidden layers (64 and 32 neurons) and a sigmoid output
3. Stop early when the validation loss stops improving, with training tracked in TensorBoard

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

TensorFlow 2.15 needs Python 3.9 to 3.11.

## Files

| File | What it is |
|---|---|
| `experiments.ipynb` | Data preparation and training |
| `prediction.ipynb` | Prediction for a single customer |
| `hyperparametertuningann.ipynb` | Grid search setup for layers, neurons and epochs |
| `salaryregression.ipynb` | Extra experiment: predicting salary from the same data |
| `app.py` | Streamlit app |
| `model.h5`, `*.pkl` | Saved model, encoders and scaler |

## Known limitations

- The test set was also used for early stopping, so the accuracy may be slightly optimistic. A separate validation set is the next step.
- Only about 20% of customers leave, so recall and F1 should be reported next to accuracy.
- The salary experiment has a mean absolute error of about 50,000, so these features say little about salary.

## Author

Sujan Aryal · [GitHub](https://github.com/sujan7787)
