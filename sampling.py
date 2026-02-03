# =========================================================
# Sampling Assignment – Credit Card Fraud Detection
# =========================================================

# -------------------- Imports --------------------
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN, SMOTETomek


# -------------------- Load Dataset --------------------
url = "https://raw.githubusercontent.com/AnjulaMehto/Sampling_Assignment/main/Creditcard_data.csv"
df = pd.read_csv(url)

print("\nDataset Loaded Successfully")
print(df.head())

print("\nOriginal Class Distribution:")
print(df["Class"].value_counts())


# -------------------- Split Features & Target --------------------
X = df.drop("Class", axis=1)
y = df["Class"]


# -------------------- Feature Scaling --------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -------------------- Sampling Techniques --------------------
sampling_methods = {
    "Sampling1": RandomOverSampler(random_state=42),
    "Sampling2": SMOTE(random_state=42),
    "Sampling3": RandomUnderSampler(random_state=42),
    "Sampling4": SMOTEENN(random_state=42),
    "Sampling5": SMOTETomek(random_state=42)
}


# -------------------- ML Models --------------------
models = {
    "M1": LogisticRegression(max_iter=1000),
    "M2": DecisionTreeClassifier(),
    "M3": RandomForestClassifier(),
    "M4": GaussianNB(),
    "M5": KNeighborsClassifier()
}


# -------------------- Training & Evaluation --------------------
results = []

for samp_name, sampler in sampling_methods.items():

    X_res, y_res = sampler.fit_resample(X_scaled, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42
    )

    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred) * 100
        results.append([model_name, samp_name, acc])


# -------------------- Create Result Table --------------------
results_df = pd.DataFrame(
    results, columns=["Model", "Sampling", "Accuracy"]
)

final_table = results_df.pivot(
    index="Model", columns="Sampling", values="Accuracy"
).round(2)

print("\n================ FINAL ACCURACY TABLE (%) ================\n")
print(final_table)


# -------------------- Best Sampling per Model --------------------
best_sampling = final_table.idxmax(axis=1)
best_accuracy = final_table.max(axis=1)

best_df = pd.DataFrame({
    "Best Sampling": best_sampling,
    "Accuracy (%)": best_accuracy
})

print("\n========== BEST SAMPLING FOR EACH MODEL ==========\n")
print(best_df)


# -------------------- Save Results --------------------
final_table.to_csv("final_accuracy_table.csv")
best_df.to_csv("best_sampling_per_model.csv")

print("\nResults saved successfully!")
