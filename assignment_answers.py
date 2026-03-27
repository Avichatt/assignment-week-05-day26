"""
Case Study: Pharmalink – B2B Medicine Distribution Platform
Assignment — Week 05 · Day 26
"""


1. Problem Identification

Q: Is this Supervised or Unsupervised learning?
A: This is SUPERVISED LEARNING.
Justification: We already have a "Target Variable" called 'will_churn_next_30d'. 
Since we are giving the model the correct answers (labels) to learn from, 
it is supervised.

Q: Is this Classification or Regression?
A: This is CLASSIFICATION.
Justification: We are predicting a category (1 = Churn, 0 = Active) 
instead of a continuous number like a price or weight.

Q: Which specific ML category from this week’s curriculum does this belong to?
A: This belongs to BINARY CLASSIFICATION (specifically for Churn Prediction).
Justification: There are only two possible outcomes (Yes or No).

# 
# 2. Map to the 5-Stage ML Pipeline
# 
1. Data Collection: Gather historical data columns like 'city_tier', 
   'last_order_date', and 'avg_order_value' for all 1.5M pharmacies.
2. Data Preprocessing: Convert the 'store_type' column (independent/chain) 
   into numbers (0 and 1) and handle any missing data in 'complaints_logged'.
3. Model Training: Use the historical data to teach a Decision Tree or 
   Logistic Regression algorithm how to identify patterns of churn.
4. Model Evaluation: Test the model on new data and check the Recall rate 
   to see how many high-revenue customers we missed.
5. Deployment: Put the model into a monthly automated system that sends 
   a list of high-risk pharmacies to the Sales Team.


3. Evaluation Strategy

Q: Should the company prioritize Precision or Recall?
A: RECALL.
Why: The CRO mentioned that losing a big account (₹8 lakh/month) is "unacceptable." 
High Recall means we catch almost EVERY potential churner before they leave.

Q: What business trade-off does this represent?
A: Safety vs. Efficiency. 
We are choosing to make some "extra" calls (low precision) to ensure we 
never miss a high-value account (high recall).


 4. Advanced Thinking

Q: How would you handle Tier-3 stores (they have different behavior)?
A: I would TRAIN SEPARATE MODELS BY CITY TIER.
Reasoning: Tier-3 pharmacies place "large but infrequent" orders. 
A single global model might think they "churned" just because they didn't 
order this month. Separate models allow the computer to learn the unique 
timing "rhythm" of each tier.


(Data Concept)

import pandas as pd


data = {
    'pharmacy_id': [101, 102, 103, 104],
    'city_tier': ['Tier-1', 'Tier-3', 'Tier-1', 'Tier-3'],
    'avg_order_value': [5000, 800000, 4500, 750000],
    'last_order_days_ago': [10, 45, 12, 50],
    'will_churn_next_30d': [0, 0, 1, 0]
}

df = pd.DataFrame(data)

print("--- Pharmalink Sample Data ---")
print(df)


df['city_tier_num'] = df['city_tier'].map({'Tier-1': 1, 'Tier-2': 2, 'Tier-3': 3})

print("\n--- Data after Preprocessing (Step 2) ---")
print(df[['pharmacy_id', 'city_tier', 'city_tier_num', 'avg_order_value']])

print("\nAssignment Answers and Example Code Saved Successfully.")
