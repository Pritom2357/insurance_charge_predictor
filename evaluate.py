"""Score the saved model on the held-out 20% and redraw docs/results.png."""
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

INK, MUTED, GRID, BG = "#1f1f1d", "#6b6a65", "#e4e2da", "#fcfcfb"
COLORS = {"no": ("#2a78d6", "Non-smoker"), "yes": ("#eb6834", "Smoker")}

df = pd.read_csv("insurance.csv")
X, y = df.drop(columns="charges"), df["charges"]
# same split as train.py, so these rows were never seen in training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with open("insurance_stacking_regressor.pkl", "rb") as f:
    model = pickle.load(f)
baseline = Pipeline([("pre", clone(model.named_steps["preprocessor"])), ("lr", LinearRegression())]).fit(X_train, y_train)

pred = model.predict(X_test)
print(f"{len(X_train)} training rows, {len(X_test)} test rows")
for name, p in (("Linear regression", baseline.predict(X_test)), ("Stacking (RF + GB)", pred)):
    print(f"{name:20s} R2 {r2_score(y_test, p):.3f}   MAE ${mean_absolute_error(y_test, p):,.0f}   RMSE ${root_mean_squared_error(y_test, p):,.0f}")

# the app must offer exactly the categories the encoder learned, or the input is silently ignored
seen = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehotencoding"].categories_
assert [list(c) for c in seen] == [["female", "male"], ["no", "yes"], ["northeast", "northwest", "southeast", "southwest"]]

fig, ax = plt.subplots(figsize=(8, 6), dpi=200, facecolor=BG)
ax.set_facecolor(BG)
top = 66_000
ax.plot([0, top], [0, top], color=MUTED, lw=1.2, ls=(0, (4, 4)), zorder=1)
ax.text(56_500, 54_300, "perfect prediction", color=MUTED, fontsize=9, ha="center", va="center", rotation=35, rotation_mode="anchor")
for key, (color, label) in COLORS.items():
    m = (X_test["smoker"] == key).to_numpy()
    ax.scatter(y_test[m], pred[m], s=42, color=color, edgecolor=BG, linewidth=0.8, label=label, zorder=3)
ax.set(xlim=(0, top), ylim=(0, top), xlabel="Actual charge", ylabel="Predicted charge")
money = matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}k" if v else "0")
ax.xaxis.set_major_formatter(money); ax.yaxis.set_major_formatter(money)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.spines[:].set_visible(False); ax.tick_params(length=0, colors=MUTED)
ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK)
ax.legend(facecolor=BG, edgecolor="none", framealpha=1, loc="upper left", labelcolor=INK, handletextpad=0.3)
ax.set_title(f"Predicted vs actual charge on {len(X_test)} unseen people", loc="left", color=INK, fontsize=13, fontweight="bold", pad=14)
Path("docs").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("docs/results.png", facecolor=BG)
