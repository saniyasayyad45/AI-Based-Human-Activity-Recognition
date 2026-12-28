
import joblib
import pandas as pd
from pathlib import Path

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load the saved model
MODEL_PATH = PROJECT_ROOT / "models" / "posturesense_xgboost.pkl"

# Load activity labels
LABELS_PATH = PROJECT_ROOT / "models" / "activity_labels.csv"

model = joblib.load(MODEL_PATH)
activity_labels = pd.read_csv(LABELS_PATH)

# Create activity ID-to-name mapping
activity_mapping = dict(
    zip(
        activity_labels["activity_id"] - 1,
        activity_labels["activity_name"]
    )
)


def predict_activity(sensor_data):
    """
    Predict human activity from 561 sensor features.

    Parameters:
        sensor_data: A list or array containing 561 feature values.

    Returns:
        The predicted activity name.
    """

    # Convert input into a DataFrame
    input_data = pd.DataFrame([sensor_data])

    # Validate the number of features
    if input_data.shape[1] != 561:
        raise ValueError(
            f"Expected 561 features, received {input_data.shape[1]}"
        )

    # Generate prediction
    prediction = int(model.predict(input_data)[0])

    # Convert predicted ID into activity name
    activity_name = activity_mapping[prediction]

    return activity_name




if __name__ == "__main__":

    # Load test dataset
    X_test = pd.read_csv(
        PROJECT_ROOT / "data" / "Test" / "X_test.txt",
        sep=r"\s+",
        header=None
    )

    y_test = pd.read_csv(
        PROJECT_ROOT / "data" / "Test" / "y_test.txt",
        header=None
    ).squeeze()

    results = []

    # Select one sample from each of the 12 activities
    for activity_id in sorted(y_test.unique()):

        sample_index = y_test[y_test == activity_id].index[0]

        sample = X_test.iloc[sample_index].tolist()

        actual_activity = activity_mapping[int(activity_id) - 1]
        predicted_activity = predict_activity(sample)

        results.append({
            "Actual Activity": actual_activity,
            "Predicted Activity": predicted_activity,
            "Correct": actual_activity == predicted_activity
        })

    results_df = pd.DataFrame(results)

    print("\nPOSTURESENSE - ALL ACTIVITY SAMPLE TEST")
    print(results_df.to_string(index=False))

    correct = results_df["Correct"].sum()
    total = len(results_df)

    print(f"\nCorrect predictions: {correct}/{total}")
    print(f"Sample accuracy: {correct / total * 100:.2f}%")
