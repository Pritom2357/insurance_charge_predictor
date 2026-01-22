import gradio as gr
import pandas as pd
import pickle
import numpy as np

with open('insurance_stacking_regressor.pkl', 'rb') as file:
    model = pickle.load(file)

## main logic


def predict_insurance(age, sex, bmi, children, smoker, region):

    input_df = pd.DataFrame([[
            age, sex, bmi, children, smoker, region
        ]],
        columns= [
            'age', 'sex', 'bmi', 'children', 'smoker', 'region'
        ]
    )

    prediction = model.predict(input_df)[0]
    return round(prediction, 2)

inputs = [
    gr.Number(label="Age", value=40),
    gr.Radio(["male", "female"], label="Gender"),
    gr.Number(label="BMI", value=23),
    gr.Slider(0, 5, step=1, label="Number of Children"),
    gr.Radio(["true", "false"], label="Smokes?"),
    gr.Radio(["southeast", "southwest", "northwest", "northeast"], label="Region"),
]



app = gr.Interface(
    fn=predict_insurance,
    inputs=inputs,
    outputs='text',
    title='Insurance Charge Predictor'
)

## launch
app.launch(share=True)