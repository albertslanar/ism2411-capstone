"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Albert Slanar
Date: December 6th 2026

Business Questions:
1. How does default rate change with credit score?
2. Which industries make or lose the most money per dollar lent?
3. Do higher interest rates make up for higher losses?

AI Disclosure: I chose the business questions, did my own inspection checks and filled in most of the
code provided in a skeleton. Claude helped me with code that wasn't in the skeleton, confirmed the data problems I found, and suggested fixes for errors in my code.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. LOAD
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# My inspection checks
print((df["Employees"] == 9999).sum())   # how many businesses have 9999 employees
print((df["Employees"] == 0).sum())      # how many businesses have 0 employees
print(df[df["Employees"] == 0]["Industry"].value_counts())
# Problem: inconsistent spelling in Industry (Professional Services vs professional services)
print(df["Industry"].value_counts())

# 2. CLEAN
# Data quality issues found:
# 1. Column names had capitals and spaces
# 2. Industry had inconsistent capitals and spaces, plus two misspellings (Resturants, Constrction)
# 3. loan_amount and profit were stored as text with "$" and ","
# 4. application_date was stored as text; 50 dates are blank or invalid
# 5. 40 exact duplicate rows
# 6. 128 blank regions
# 7. 91 blank credit scores
# 8. 3 impossible values: 9999 employees

df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())

df.info()

# fixes capitals and extra spaces in industry names, then counts each name to find spelling mistakes, so each industry is counted once

df["industry"] = df["industry"].replace({"Resturants": "Restaurants", "Constrction": "Construction"})
print(df["industry"].value_counts()) 
# To fix the two misspelled industry names(Resturants and Constrction). This fixes the two misspelled names so they merge with the correct ones.

# Now it shows that numbers are as text (non-null, Dtype str) => change those to numbers
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)
# That removed "$" and ",", so the amounts can be used in calculations

# Date column also shows that dates are str dtype
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
# This changed str dates to datetime64 dates, so they work as real dates

df.info()
print("Blank dates:", df["application_date"].isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate loan IDs:", df["loan_id"].duplicated().sum())
# To check for blank dates and duplicates
# Shows that there are 40 duplicate rows, 50 blank dates and 40 duplicate IDs

df = df.drop_duplicates()
print("Shape after duplicates:", df.shape)
# To remove exact duplicate rows so no loan is counted twice

# Before removing duplicates: 4872 rows had a region and 128 were blank
df["region"] = df["region"].fillna("Unknown")
# Labels blank regions "Unknown" so those loans are not lost when grouping

# credit_score: left blank so no loan gets a made-up score
# application_date: left blank because my questions do not use the date

# check for impossible values, and count loans per region and status
print(df.isnull().sum())
print(df[["loan_amount", "interest_rate", "credit_score", "employees", "profit"]].describe())
print(df["region"].value_counts())
print(df["loan_status"].value_counts())

# 9999 employees looks like a typed placeholder, not a real small business
df = df[df["employees"] != 9999]
print("Clean shape:", df.shape)
print(df["employees"].describe())

#  3. DERIVED COLUMNS
# (new columns I create for each question are built inside questions 5-7: score_range and rate_range)

# 4. DESCRIPTIVE SUMMARY
# (describe() and value counts are printed in sections 1 and 2 above)

# 5. Business Question 1
# How does default rate change with credit score?
# Data that matters: credit_score and loan_status
# First step is to separate credit scores into small groups (FICO Score Ranges)
df["score_range"]=pd.cut(df["credit_score"], bins=[300, 579, 669, 739, 799, 850], labels=["<580", "580-669", "670-739", "740-799","800+"])
print(df["score_range"].value_counts().sort_index())

# Only finished loans because the ones in progress have uncertain result
finished=df[df["loan_status"].isin(["Paid Off", "Default"])].copy()
finished["defaulted"] = finished["loan_status"] == "Default"
print(finished["score_range"].value_counts().sort_index())
# Output shows only 36 loans in "<580" and 16 in "800+", so the results for those two groups probably aren't as reliable.

default_rate = finished.groupby("score_range", observed=False)["defaulted"].mean() * 100
print(default_rate.round(3))

plt.figure()
ax = default_rate.plot(kind="bar")
ax.bar_label(ax.containers[0], fmt="%.1f%%")
plt.title("Default Rate by Credit Score (Finished Loans Only)")
plt.xlabel("Credit Score")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=0)
plt.margins(y=0.1)
plt.tight_layout()
plt.savefig("charts/q1_default_rate.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Among finished loans, the default rate increases from 6.2% (scores 800+) to 77.8% (scores <580) as credit score decreases.
# Note: The first and last credit score ranges (<580 and 800+) aren't as reliable as the others because of small data sets.

# 6. Business Question 2
# Which industries make or lose the most money per dollar lent?
# Data that matters: industry, profit and loan_amount

totals = df.groupby("industry")[["profit", "loan_amount"]].sum()
print(totals)

per_dollar = totals["profit"] / totals["loan_amount"] * 100
per_dollar = per_dollar.sort_values()
print(per_dollar.round(2))

# Check: do industries differ in average credit score?
print(df.groupby("industry")["credit_score"].mean().round(3))

# Check: default rate by industry (finished loans only)
print((finished.groupby("industry")["defaulted"].mean() * 100).round(1).sort_values())

plt.figure()
ax = per_dollar.plot(kind="barh")
ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=3)
plt.title("Return per Dollar Lent by Industry (So Far)")
plt.xlabel("Total profit / total amount lent (%)")
plt.ylabel("Industry")
plt.margins(x=0.15)
plt.tight_layout()
plt.savefig("charts/q2_profit_per_dollar.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: So far, Restaurants performed the worst, losing about 6.6 cents per dollar lent, while Technology performed the best, earning about 3.2 cents. 
# The bank should review how it approves and prices restaurant loans, though many loans are still open. It should also judge loan applications not only on credit score but also on industry. 
# Restaurants average 688, within the 686-691 range of all industries, so average credit score alone does not appear to explain their losses.
 
# 7. Business Question 3
# Do higher interest rates make up for higher losses?
# Data that matters: interest_rate, profit and loan_amount
print(df["interest_rate"].describe())
# The output says that the minimum interest rate is 6.0 and the maximum is 17.5. The mean is 10.1
df["rate_range"]=pd.cut(df["interest_rate"], bins=[0, 8, 10, 12, 18], labels=["8% or less", "8-10%", "10-12%", "over 12%"])
print(df["rate_range"].value_counts().sort_index())

rate_totals = df.groupby("rate_range", observed=False)[["profit", "loan_amount"]].sum()
rate_return = rate_totals["profit"] / rate_totals["loan_amount"] * 100
print(rate_return.round(3))

# Check: average credit score and default rate by interest rate group
print(df.groupby("rate_range", observed=False)["credit_score"].mean().round(0))
finished_rates = df[df["loan_status"].isin(["Paid Off", "Default"])].copy()
finished_rates["defaulted"] = finished_rates["loan_status"] == "Default"
print((finished_rates.groupby("rate_range", observed=False)["defaulted"].mean() * 100).round(1))

plt.figure()
ax = rate_return.plot(kind="bar")
ax.bar_label(ax.containers[0], fmt="%.1f%%", padding=3)
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Return per Dollar Lent by Interest Rate (So Far)")
plt.xlabel("Interest Rate Group")
plt.ylabel("Total profit / total amount lent (%)")
plt.xticks(rotation=0)
plt.margins(y=0.15)
plt.tight_layout()
plt.savefig("charts/q3_return_by_rate.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: So far, higher rates have not made up for higher losses. Return falls from +2.2% at 8% or less to -4.7% over 12%, and turns negative in the 10–12% group.
# Recommendation: Tighten approval for loans priced over 12%, and review those at 10–12%, rather than just charging more.

# 8. SAVE
df.to_csv("data/clean_data.csv", index=False)
print("Clean data saved to data/clean_data.csv")