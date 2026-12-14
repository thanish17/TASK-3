# %% Load and check the data
from pathlib import Path
import numpy as np
import pandas as pd

out = Path("results")
out.mkdir(exist_ok=True)
data = pd.read_csv("Housing.csv")
print(data.shape, "Missing:", data.isna().sum().sum(), "Duplicates:", data.duplicated().sum())
assert not data.isna().any().any() and not data.duplicated().any()

# %% Encode the fixed categories and split once for both models
y = data.pop("price")
for col in ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]:
    data[col] = data[col].map({"yes": 1, "no": 0})
data["furnishingstatus"] = pd.Categorical(data["furnishingstatus"],
    categories=["furnished", "semi-furnished", "unfurnished"])
assert not data.isna().any().any()
X = pd.get_dummies(data, drop_first=True, dtype=int)
try:
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    use_sklearn = True
except ModuleNotFoundError:
    use_sklearn = False

if use_sklearn:
    train, test = train_test_split(X.index, test_size=0.2, random_state=42)
else:
    print("Using NumPy least squares")
    order = np.random.RandomState(42).permutation(len(X))
    test, train = np.split(order, [int(np.ceil(len(X)*0.2))])
print("Training:", len(train), "Test:", len(test))
actual = y.loc[test]
predictions = pd.DataFrame({"area": X.loc[test, "area"], "actual": actual})
scores, weights = [], {}

# %% Fit and evaluate on unseen homes
for name, features in [("Simple", X[["area"]]), ("Multiple", X)]:
    a, b = features.loc[train], features.loc[test]
    if use_sklearn:
        model = LinearRegression().fit(a, y.loc[train])
        pred = model.predict(b)
        coef = np.r_[model.intercept_, model.coef_]
        mae = mean_absolute_error(actual, pred)
        mse = mean_squared_error(actual, pred)
        r2 = r2_score(actual, pred)
    else:
        coef = np.linalg.lstsq(np.c_[np.ones(len(a)), a], y.loc[train], rcond=None)[0]
        pred = coef[0] + b.to_numpy() @ coef[1:]
        error = actual - pred
        mae, mse = error.abs().mean(), (error**2).mean()
        r2 = 1 - mse / actual.var(ddof=0)
    assert np.isfinite(pred).all()
    weights[name] = pd.Series(coef, index=["intercept", *features.columns])
    predictions[name] = pred
    scores.append([name, mae, mse, np.sqrt(mse), r2])

metrics = pd.DataFrame(scores, columns=["Model","MAE","MSE","RMSE","R2"])
coefficients = pd.DataFrame(weights).reindex(weights["Multiple"].index)
print(metrics.to_string(index=False, float_format="{:,.5f}".format))
print(coefficients.round(2))
metrics.to_csv(out/"metrics.csv", index=False)
coefficients.to_csv(out/"coefficients.csv", index_label="term")
predictions.to_csv(out/"predictions.csv", index_label="row_index")

# %% Visualize the regression line and prediction errors
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    print("Install matplotlib to regenerate the figure.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(12,5), layout="constrained")
    ax, bx = axes
    ax.scatter(X.loc[train,"area"], y.loc[train]/1e6, s=14, color="#a3b7c6", label="Train")
    ax.scatter(predictions.area, actual/1e6, s=20, color="#007975", label="Test")
    grid = np.linspace(X.area.min(), X.area.max(), 100)
    w = weights["Simple"]
    ax.plot(grid, (w["intercept"]+w["area"]*grid)/1e6, color="#c64d21", label="Fitted line")
    ax.set(title="Simple regression", xlabel="Area", ylabel="Price (millions)")
    bx.scatter(actual/1e6, predictions.Multiple/1e6, color="#007975", s=22, label="Test")
    bx.plot([0,14],[0,14], "--", color="#c64d21", label="Perfect prediction")
    bx.set(title="Multiple regression", xlabel="Actual price (millions)", ylabel="Predicted price (millions)")
    for panel in axes:
        panel.legend()
        panel.grid(alpha=.15)
    fig.savefig(out/"regression.png", dpi=160)
    plt.show()
