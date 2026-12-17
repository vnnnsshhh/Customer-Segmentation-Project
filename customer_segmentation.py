"""
CUSTOMER SEGMENTATION PROJECT
Method: K-Means clustering
Dataset: customer_dataset.csv (simulated sample data)
Run: python customer_segmentation.py
Dependencies: pandas, numpy, matplotlib, scikit-learn
"""
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

df = pd.read_csv("customer_dataset.csv")

features = [
    "Age", "Annual_Income_INR", "Total_Spend_Last_Year_INR",
    "Purchase_Frequency_Per_Year", "Days_Since_Last_Purchase",
    "Average_Order_Value_INR", "Website_Visits_Per_Month"
]

# Prepare and standardize data so variables with large scales do not dominate.
X = df[features].fillna(df[features].median())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Group customers into four clusters.
model = KMeans(n_clusters=4, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X_scaled)

print("Silhouette score:", round(silhouette_score(X_scaled, df["Cluster"]), 3))
print("\\nCluster profile:")
print(df.groupby("Cluster")[features].mean().round(2))

# Assign understandable names using average behavior in each cluster.
profiles = df.groupby("Cluster")[features].mean()
names = {}
for cluster, row in profiles.iterrows():
    if row["Days_Since_Last_Purchase"] > 50:
        names[cluster] = "At-Risk Customers"
    elif row["Total_Spend_Last_Year_INR"] > 750 and row["Purchase_Frequency_Per_Year"] > 9:
        names[cluster] = "High-Value Customers"
    elif row["Purchase_Frequency_Per_Year"] > 5:
        names[cluster] = "Regular Customers"
    else:
        names[cluster] = "Budget-Conscious Customers"

df["Segment"] = df["Cluster"].map(names)
df.to_csv("segmented_customers.csv", index=False)

print("\\nSegment summary:")
print(df.groupby("Segment").agg(
    Customers=("Customer_ID", "count"),
    Average_Annual_Spend=("Total_Spend_Last_Year_INR", "mean"),
    Average_Purchases=("Purchase_Frequency_Per_Year", "mean"),
    Average_Days_Since_Last_Purchase=("Days_Since_Last_Purchase", "mean")
).round(2))

# Visualize the segments.
df.groupby("Segment").size().plot(kind="bar", title="Customers in Each Segment")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("segment_customer_counts.png", dpi=150)
plt.show()

for segment, group in df.groupby("Segment"):
    plt.scatter(group["Annual_Income_INR"], group["Total_Spend_Last_Year_INR"],
                alpha=0.6, label=segment)
plt.xlabel("Annual Income (INR)")
plt.ylabel("Annual Spend (INR)")
plt.title("Income vs Annual Spend by Customer Segment")
plt.legend()
plt.tight_layout()
plt.savefig("income_vs_spend.png", dpi=150)
plt.show()
