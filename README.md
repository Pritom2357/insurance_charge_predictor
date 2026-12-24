# What will this person's medical insurance cost?

![Predicted against actual charges, next to the app](docs/cover.jpg)

## The problem

Two people of the same age can face very different medical insurance charges. Which facts about a person drive the price, and how closely can we guess it?

## The solution

A small web app. You enter six facts: age, sex, body mass index (BMI), number of children, whether the person smokes, and region. It estimates the yearly charge.

![The app estimating a charge for a 40-year-old smoker](docs/app.jpg)

## The thinking behind it

- **Try several methods and keep the best.** I compared five, from a straight line through the data (linear regression) to groups of decision trees that vote or correct each other.
- **Ask two experts instead of one.** The final model combines two of them. Each makes its own guess, and a third, simple model learns how much to trust each one.
- **Test on strangers.** I hid 268 of the 1,338 people from the models and used only them for scoring.

## The results

| Model | Typical miss | How much of the price variation it explains |
|---|---|---|
| Straight line (linear regression) | $4,181 | 78% |
| Random forest | $2,542 | 86% |
| Vote of three models | $2,523 | 88% |
| Gradient boosting | $2,430 | 88% |
| **Two experts combined (stacking)** | **$2,397** | **88%** |

**The final model's typical miss is 43% smaller than the straight line's.** Most of that comes from using decision trees at all. Combining two models adds only a little over gradient boosting alone.

Smoking matters most in the example I tried. For a 40-year-old man with a BMI of 30 and one child, living in the southeast, the estimate is **$33,770** if he smokes and **$6,602** if he doesn't.

![Predicted and actual charges](docs/results.png)

Each dot is a person, and dots on the line are perfect guesses. The clear misses are some non-smokers whose real charges were far higher than the estimate. The six facts don't seem to explain them, so I would look for better facts before a bigger model.

<sub>In technical terms: mean absolute error, R² 0.784 for linear regression and 0.879 for stacking, RMSE $5,796 and $4,340. Stacking of a random forest and gradient boosting with a ridge meta-model.</sub>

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
| `ml_final_exam.ipynb` | The five-model comparison |
