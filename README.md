# Task 3 | House price prediction
AI & ML internship • Linear regression

How much does knowing a home's amenities improve a prediction based on area alone?

![Area regression and prediction comparison](results/regression.png)

## Method
Housing.csv contains 545 homes and 13 columns, with no missing values or duplicate rows. The target is price. Six yes/no fields use 1/0. Two indicator columns represent furnishing status, with furnished as the reference. The simple model uses area. The multiple model uses all 12 original predictors, producing 13 encoded terms. Both fit ordinary least squares on the same 436 training homes and use the same 109 test homes (80/20 split, seed 42).

## Test results

| Model | MAE | MSE | RMSE | R² |
|---|---:|---:|---:|---:|
| Area only | 1,474,748 | 3,675,286,604,768 | 1,917,104 | 0.2729 |
| All features | 970,043 | 1,754,318,687,331 | 1,324,507 | 0.6529 |

The multiple model reduced average absolute error by 34.2%. It explained about 65.3% of test price variation. Large errors remain, especially among expensive homes. A single split limits how precisely we can estimate future performance. Prices and areas use the original dataset units. MSE uses squared price units.

## Reading the coefficients
The area-only equation is **price = 2,512,254.26 + 425.73 × area**. An extra 100 area units corresponds to about 42,573 more in predicted price. The intercept extrapolates to zero area, outside the observed range.

With the other features held fixed, the same increase corresponds to about 23,597. The smaller slope suggests that area shares predictive information with other features. One more bathroom adds about 1,094,445 to the prediction. An unfurnished home is predicted to cost about 413,645 less than a furnished one with otherwise identical features. These associations do not establish causation.

## Run in VS Code
Extract the folder, open it in VS Code and run in its terminal.

```powershell
python -m pip install -r requirements.txt
python task3.py
```

Alternatively, select the same Python environment as the kernel in Task3.ipynb and click Run All. The results folder contains metrics, coefficients, predictions by zero-based source row and the chart. Blank simple-model coefficients indicate omitted features.

The main code uses scikit-learn and Matplotlib. The included results were calculated using the NumPy least-squares fallback and the preview chart was drawn with Pillow because scikit-learn and Matplotlib were unavailable during verification. Running with the listed packages regenerates the chart with Matplotlib.

## Interview questions

1. **What assumptions does linear regression make?** The conditional mean is linear in the coefficients, errors have zero conditional mean, and predictors have no perfect multicollinearity. Classical standard errors assume independent errors with constant variance. Normal errors support exact small-sample tests.
2. **How do you interpret a coefficient?** It is the change in predicted price per unit increase in a predictor, holding other inputs fixed. A binary coefficient compares 1 with 0.
3. **What does R² mean?** It equals one minus the ratio of squared prediction error to total variation around the observed mean. One is a perfect fit. A negative test score means the test mean would give smaller squared error.
4. **When prefer MSE over MAE?** Use MSE when large errors are disproportionately costly. Doubling an error quadruples its squared penalty.
5. **How can you detect multicollinearity?** Inspect predictor correlations and variance inflation factors. A high VIF means a predictor is largely explained by the others, making its coefficient less stable.
6. **Simple versus multiple regression?** Simple regression uses one predictor. Multiple regression estimates simultaneous effects of several predictors.
7. **Can it classify?** Thresholding fitted values is possible, but predictions can fall outside zero to one. Logistic regression is usually preferable for binary probabilities.
8. **What if assumptions fail?** Nonlinearity can cause systematic prediction errors. Unequal variance or dependent errors can invalidate conventional standard errors. Inspect residual plots and consider transformations or robust inference as appropriate.
