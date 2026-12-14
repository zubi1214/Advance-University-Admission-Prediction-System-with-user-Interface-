
from flask import Flask, render_template, request
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error

app = Flask(__name__)

# Month Names
months = [
    (1, "January"), (2, "February"),
    (3, "March"), (4, "April"),
    (5, "May"), (6, "June"),
    (7, "July"), (8, "August"),
    (9, "September"), (10, "October"),
    (11, "November"), (12, "December")
]

# Load CSV Data
data = pd.read_csv("admission_data.csv")

# Input and Output
X = data[["Year", "Month"]]
y = data["Admissions"]

# Machine Learning Model
preprocessor = ColumnTransformer([
    ("month", OneHotEncoder(handle_unknown="ignore"), ["Month"])
], remainder="passthrough")

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Model Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

error = mean_absolute_percentage_error(
    y_test, test_predictions
)

accuracy = max(0, (1 - error) * 100)

# Train Final Model
model.fit(X, y)


# Home Page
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


# Prediction Function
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

        # Check Old Data
        old_data = data[
            (data["Year"] == year) &
            (data["Month"] == month)
        ]

        if not old_data.empty:

            prediction = int(
                old_data.iloc[0]["Admissions"]
            )

            result_type = "Actual Historical Admissions"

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

            new_data = pd.DataFrame({
                "Year": [year],
                "Month": [month]
            })

            result = model.predict(new_data)[0]

            prediction = max(0, round(result))

            result_type = "AI Future Prediction"

        return render_template(
            "index.html",
            months=months,
            prediction=prediction,
            accuracy=round(accuracy, 2),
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


# Start Flask Server
if __name__ == "__main__":
    app.run(debug=True)
