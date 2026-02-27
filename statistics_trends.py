import pandas as pd

import matplotlib.pyplot as plt

import seaborn as sns

import scipy.stats as stats

df = pd.read_csv("cleaned_dataset.csv")

my_cols = ['price', 'discount_percent', 'rating', 'total_revenue', 'profit']

clean_data = df[my_cols].dropna()



price_info = clean_data['price']



m1 = price_info.mean()

m2 = price_info.var()

m3 = price_info.skew()

m4 = price_info.kurtosis()



print("--- Statistics for Price Column ---")

print(f"Mean: {m1}")

print(f"Variance: {m2}")

print(f"Skewness: {m3}")

print(f"Kurtosis: {m4}")

print("-----------------------------------")



# I am using a line plot to see how discount changes affect the profit

plt.figure(figsize=(10, 6))

sns.lineplot(x='discount_percent', y='profit', data=clean_data, color='teal')

plt.title("How Discounts Impact Profitability")

plt.xlabel("Discount (%)")

plt.ylabel("Profit (INR)")

plt.savefig("relational_plot.png")



# I am only showing the top 5 categories so the bar chart is not crowded

plt.figure(figsize=(10, 6))

top_5_cats = df['product_category'].value_counts().nlargest(5)

sns.barplot(x=top_5_cats.index, y=top_5_cats.values)

plt.title("Top 5 Product Categories by Market Share")

plt.xlabel("Category Name")

plt.ylabel("Number of Products")

plt.savefig("categorical_plot.png")



# Making a heatmap with only the selected 5 columns for better clarity

plt.figure(figsize=(8, 6))

correlations = clean_data.corr()

sns.heatmap(correlations, annot=True, cmap='RdBu', center=0)

plt.title("Correlation Between Key Sales Metrics")

plt.tight_layout()

plt.savefig("statistical_plot.png")



print("All plots and stats have been saved successfully!")