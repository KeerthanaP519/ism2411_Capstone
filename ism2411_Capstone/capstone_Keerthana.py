
"""
ISM2411 Capstone — IT Help Desk Analysis
Author: Your Name

Dataset: IT Help Desk Tickets
"""

import pandas as pd

df = pd.read_csv("data/capstone_it_helpdesk.csv")   # your dataset's file name
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())