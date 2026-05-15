import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Step 1: Load Excel dataset
data = pd.read_excel(
    r"C:\Users\alifa\Desktop\UniKL Forms\SEM 5\RESEARCH METHODOLOGY\face-biometric-recognition-project\data.xlsx"
)

# Step 2: Display dataset
print("======================================")
print("Face Biometric Recognition Dataset")
print("======================================")
print(data)

# Step 3: Add recognition status column
data["RecognitionStatus"] = (
    data["ActualIdentity"] == data["PredictedIdentity"]
)

# Step 4: Calculate accuracy
accuracy = accuracy_score(
    data["ActualIdentity"],
    data["PredictedIdentity"]
)

print("\n======================================")
print("Recognition Accuracy")
print("======================================")
print(round(accuracy * 100, 2), "%")

# Step 5: Display recognition results
print("\n======================================")
print("Recognition Result")
print("======================================")
print(
    data[
        [
            "SampleID",
            "ActualIdentity",
            "PredictedIdentity",
            "SimilarityScore",
            "RecognitionStatus"
        ]
    ]
)

# Step 6: Display confusion matrix
print("\n======================================")
print("Confusion Matrix")
print("======================================")
cm = confusion_matrix(
    data["ActualIdentity"],
    data["PredictedIdentity"]
)
print(cm)

# Step 7: Display classification report
print("\n======================================")
print("Classification Report")
print("======================================")
report = classification_report(
    data["ActualIdentity"],
    data["PredictedIdentity"]
)
print(report)

# Step 8: Calculate average similarity score
average_score = data["SimilarityScore"].mean()

print("\n======================================")
print("Average Similarity Score")
print("======================================")
print(round(average_score, 2))

# Step 9: Interpretation
if accuracy >= 0.90:
    interpretation = (
        "The face biometric recognition system has high accuracy."
    )
elif accuracy >= 0.70:
    interpretation = (
        "The face biometric recognition system has moderate accuracy."
    )
else:
    interpretation = (
        "The face biometric recognition system has low accuracy."
    )

print("\n======================================")
print("Interpretation")
print("======================================")
print(interpretation)

# Step 10: Save updated results to Excel
output_excel = (
    r"C:\Users\alifa\Desktop\UniKL Forms\SEM 5\RESEARCH METHODOLOGY"
    r"\face-biometric-recognition-project\recognition_result.xlsx"
)

data.to_excel(output_excel, index=False)

print("\nUpdated recognition result saved successfully.")
print("File location:")
print(output_excel)

# Step 11: Plot similarity score chart
plt.figure(figsize=(8, 5))

plt.bar(
    data["SampleID"],
    data["SimilarityScore"]
)

plt.title("Face Recognition Similarity Score")
plt.xlabel("Sample ID")
plt.ylabel("Similarity Score")

# Similarity score usually between 0 and 1
plt.ylim(0, 1)

plt.xticks(rotation=45)
plt.tight_layout()

# Save chart
chart_path = (
    r"C:\Users\alifa\Desktop\UniKL Forms\SEM 5\RESEARCH METHODOLOGY"
    r"\face-biometric-recognition-project\similarity_score_chart.png"
)

plt.savefig(chart_path)

print("\nChart saved successfully.")
print("Chart location:")
print(chart_path)

# Show chart
plt.show()