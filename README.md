# Insurance Charge Predictor

![Predicted against actual charges, next to the app](docs/cover.jpg)

Estimates a person's yearly medical insurance charge from six facts about them: age, sex, BMI, number of children, smoking and region. A random forest and a gradient boosting model each make a guess, and a ridge regression learns how to blend the two.

## Results

Scored on 268 people the model never saw during training (20% of 1,338):

| Model | R² | Mean absolute error | RMSE |
|---|---|---|---|
| Linear regression (baseline) | 0.784 | $4,181 | $5,796 |
| **Stacking: random forest + gradient boosting** | **0.879** | **$2,397** | **$4,340** |

![Predicted vs actual charge](docs/results.png)

Most people sit close to the line. The visible misses are a group of non-smokers whose real charges were far above the estimate. The six inputs don't seem to separate them from similar people, so I would look for better features before a bigger model.

## The app

![Gradio app predicting a charge for a 40-year-old smoker](docs/app.jpg)

Same person, one change: a 40-year-old man with a BMI of 30, one child, living in the southeast is estimated at **$33,770** if he smokes and **$6,602** if he does not.

## Run it

Tested on Python 3.13.

```bash
git clone https://github.com/Pritom2357/insurance_charge_predictor.git
cd insurance_charge_predictor
python -m venv venv
venv\Scripts\activate          # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt

python app.py                  # open the app (also prints a temporary public link)
python evaluate.py             # reproduce the table and chart above
python train.py                # retrain and overwrite the saved model
```

## How it works

1. **Preprocess:** fill gaps, scale the numbers, one-hot encode the categories
2. **Stack:** random forest and gradient boosting, combined by ridge regression over 5-fold predictions
3. **Save:** preprocessing and model go into one pickle, so the app and the training script can't drift apart

| File | Role |
|---|---|
| `train.py` | Builds and saves the pipeline |
| `evaluate.py` | Held-out scores and the chart |
| `app.py` | Gradio interface |
| `ml_final_exam.ipynb` | The exploration this grew out of |
