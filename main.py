
from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# =====================================
# 1. MONTH NAMES
# =====================================

months = [
    (1, "January"), (2, "February"),
    (3, "March"), (4, "April"),
    (5, "May"), (6, "June"),
    (7, "July"), (8, "August"),
    (9, "September"), (10, "October"),
    (11, "November"), (12, "December")
]

# =====================================
# 2. LOAD CSV DATA
# =====================================

data = pd.read_csv("admission_data.csv")

data["Year"] = pd.to_numeric(data["Year"])
data["Month"] = pd.to_numeric(data["Month"])
data["Admissions"] = pd.to_numeric(data["Admissions"])

data = data.sort_values(
    ["Year", "Month"]
).reset_index(drop=True)

# =====================================
# 3. INPUT AND OUTPUT
# =====================================

X = data[["Year", "Month"]]
y = data["Admissions"]

# =====================================
# 4. MONTH ENCODING
# =====================================

preprocessor = ColumnTransformer([
    (
        "month",
        OneHotEncoder(handle_unknown="ignore"),
        ["Month"]
    )
], remainder="passthrough")

# =====================================
# 5. CREATE MACHINE LEARNING MODEL
# =====================================

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# =====================================
# 6. HISTORICAL MODEL TESTING
# =====================================

if len(data) >= 3:

    test_predictions = cross_val_predict(
        model,
        X,
        y,
        cv=LeaveOneOut()
    )

    error_data = pd.DataFrame({
        "Month": data["Month"],
        "Actual": y,
        "Predicted": test_predictions
    })

    # Calculate percentage error
    error_data["Error"] = (
        abs(
            error_data["Actual"] -
            error_data["Predicted"]
        )
        / error_data["Actual"].abs().replace(0, pd.NA)
    ) * 100

    error_data = error_data.dropna(
        subset=["Error"]
    )

    # Overall historical error
    if not error_data.empty:
        overall_error = error_data["Error"].mean()
        overall_accuracy = max(0, 100 - overall_error)
    else:
        overall_error = None
        overall_accuracy = None

else:

    error_data = pd.DataFrame()
    overall_error = None
    overall_accuracy = None

# =====================================
# 7. TRAIN FINAL MODEL
# =====================================

model.fit(X, y)

# =====================================
# 8. HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template(
        "index.html",
        months=months,
        prediction=None,
        accuracy=None,
        year=None,
        month=None,
        error=None
    )

# =====================================
# 9. PREDICTION FUNCTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        year = int(request.form["year"])
        month = int(request.form["month"])

        if year < 2000 or year > 2100:
            raise ValueError("Enter a valid year.")

        if month < 1 or month > 12:
            raise ValueError("Select a valid month.")

        month_name = dict(months)[month]

        latest_year = int(data["Year"].max())

        # =====================================
        # 10. CHECK HISTORICAL DATA
        # =====================================

        old_data = data[
            (data["Year"] == year) &
            (data["Month"] == month)
        ]

        if not old_data.empty:

            prediction = int(
                old_data.iloc[0]["Admissions"]
            )

            result_type = "Actual Historical Admissions"

            accuracy = None

        elif year <= latest_year:

            return render_template(
                "index.html",
                months=months,
                prediction=None,
                accuracy=None,
                year=year,
                month=month,
                error="Historical data is not available for this month."
            )

        else:

            # =====================================
            # 11. FUTURE ADMISSION PREDICTION
            # =====================================

            new_data = pd.DataFrame({
                "Year": [year],
                "Month": [month]
            })

            result = model.predict(new_data)[0]

            prediction = max(0, round(result))

            result_type = "AI Future Prediction"

            # =====================================
            # 12. INDIVIDUAL MONTH RELIABILITY
            # =====================================

            if not error_data.empty:

                month_errors = error_data[
                    error_data["Month"] == month
                ]["Error"]

                # Use selected month's historical errors
                if len(month_errors) >= 2:

                    estimated_error = month_errors.mean()

                else:

                    # Use overall historical error
                    estimated_error = overall_error

                if estimated_error is not None:

                    accuracy = round(
                        max(0, 100 - estimated_error),
                        2
                    )

                else:

                    accuracy = None

            else:

                accuracy = None

        # =====================================
        # 13. DISPLAY RESULTS
        # =====================================

        return render_template(
            "index.html",
            months=months,
            prediction=prediction,
            accuracy=accuracy,
            year=year,
            month=month,
            month_name=month_name,
            result_type=result_type,
            error=None
        )

    except (ValueError, TypeError) as e:

        return render_template(
            "index.html",
            months=months,
            prediction=None,
            accuracy=None,
            year=None,
            month=None,
            error=str(e)
        )


# =====================================
# 14. START FLASK SERVER
# =====================================

if __name__ == "__main__":

    app.run(debug=True)
