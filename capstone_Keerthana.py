
"""
ISM2411 Capstone — IT Help Desk Analysis
Author: Keerthana Pallela

Data: 12/6/2026
"""
# ===================================================================
#  Business Questions 
# ===================================================================
# 1. Which ticket category cost the company the most in credits, and was it the same for every client size? 

# 2. How much lower is client satisfaction when the company misses a deadline? 

# 3. How did ticket volume change from month to month, and which month was furthest above the average? 

# 4. How do Enterprise clients differ from Small clients in average bill per ticket and credit rate? 

# ===================================================================
#  AI Disclosure: 
# ===================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===================================================================
#  1. Load
# ===================================================================

DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv("data/capstone_it_helpdesk.csv")   # your dataset's file name
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# ===================================================================
#  Cleaning Plan - Observations from the RAW data, before cleaning 
# ===================================================================

# 1. The size of the dataset in the file is 5,000 rows and 9 columns. Each row is one support ticket. This is my starting point 
#    for checking how many rows are removed during cleaning.THe plan is to compare the row count before and after cleaning.

# 2. The column names such as "Opened Date" have spaces and capitals.This importnat to change later becasue these 
#    names are easy to mistype in code. My plan is to use lowercase names with underscores (opened_date).

# 3. I also observed duplicate rows there are 40 rows that are exact copies of others. Counting a ticket twice inflates 
#    ticket counts and billing totals. The plan is to remove the extra copies and keep one of each.

# 4. Dates are stored as text. There are 27 blanks, 29 entries like "TBD" or "00/00/0000", and 47 real dates written in
#    a different style, such as "April 4 2025" This is an problem becasue the computer cannot group tickets by month until
#    these are proper dates. SO I have to convert all readable dates to one format. Mark the rest as missing, and leave those 
#    tickets out of time-based charts.

# 5. The same category is typed in several ways, with extra spaces, odd capitals, and misspellings ("Netwrok", "hard ware").
#    So one type of problem would be counted as several. Do some aesthetic changes and fix spaces and capitals, then correct 
#    the misspellings.

# 6. 120 tickets do not say how the client contacted us. Therefor these tickets cannot be assigned to a channel. Label them 
#    "Unknown" so they stay in the other totals.

# 7. In the resolution hours (time taken to fix a ticket) colume four tickets show 9999 hours, which is more than a year. 
#    Most tickets (75%) were fixed within 12.6 hours. Another 22 tickets show 0 hours. But values like 9999 make the average 
#    repair time look much longer than it really is. My plan is to treat 9999 as missing, but keep the rest of the ticket.
#    Keep the zeros, assuming they were fixed almost immediately.

# 8. Amounts are stored as text with "$" and commas. There are 739 negative amounts, which are credits given to clients when
#    we missed the service deadline (SLA). The text cannot be added up. The credits show what slow service costs the company. 
#    Convert to numbers and keep the negative values.

# 9. 702 tickets (about 14%) have no satisfaction score, possibly because the client skipped the survey. This matters because 
#    guessing the scores could give a false picture of how happy clients are. Just leave them blank and make sure to average only 
#    the actual answers.



# ===================================================================
#  2. Cleaning Data - 
# ===================================================================

print("---Clean Data---")

# Standardize column names
# Reason: "Opened Date" and "Billed Amount" are easy to mistype in every later
# Lowercase with underscore is consistent so groupby; opened_date and billed_amount are not
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
# Reason: a ticket entered twice would be billed twice and would inflate ticket counts, 
# credit totals and the busiest-month count. This is done first so  every later
# count (blanks, placeholders) is not inflated by the copies.
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().copy()
print("Shape after removing duplicates:", df.shape)

# Convert opened_date to real dates
# Reason: Convert the opened_date column from text into a date format that Python can recognize which is 
# month and day of the week. errors="coerce" turns junk into NaT (missing date) instead of crashing.
raw_dates = df["opened_date"]
df["opened_date"] = pd.to_datetime(raw_dates, errors="coerce")
print("Dates that became NaT after pass 1:", df["opened_date"].isna().sum())

# Try converting dates that were not recongnized.
# Reason: These are real tickets, so we want to include them in our date analysis.
failed = df["opened_date"].isna() & raw_dates.notna()
df.loc[failed, "opened_date"] = pd.to_datetime(
    raw_dates[failed], format="mixed", errors="coerce"
)

# Leave dates blank if Python still cannot recognize them as valid dates.
# Reason: Guessing a date could put a ticket in the wrong month or weekday.These 
# tickets are excluded from date-related questions but kept for other analyses

# Display how many dates are still missing after trying to fix them.
print("Dates still missing after pass 2:", df["opened_date"].isna().sum())

# Fix category typos
# Reason: "Network", "network " and "Netwrok" would be counted as three categories,
# and without fixing it, it would be splitting the credit dollars and ticket counts
# for one problem type
df["category"] = df["category"].str.strip().str.title()
print(df["category"].value_counts())            # spot the misspellings

# Correct the remaining misspellings that strip().title() did not fix
df["category"] = df["category"].replace(
    {"Netwrok": "Network", "Hard Ware": "Hardware"}
)
print(df["category"].value_counts())            # should show exactly 8 categories

# Clean the priority, channel, and client_size columns.
# Reason: Extra spaces or inconsistent capitalization could make the same
# category appear as multiple different values in our analysis.
for col in ["priority", "channel", "client_size"]:
    df[col] = df[col].str.strip().str.title()

# Handle missing channels
# Reason: 120 tickets have no channel. Leaving them blank would drop them from channel comparisons. 
# Labeling them "Unknown" keeps the tickets in the data while clearly showing they are missing channel information. 
# Also guessing one would make a channel look busier than it is 
df["channel"] = df["channel"].fillna("Unknown")

# Convert billed_amount from text to numbers(float)
# Reason: text like "$1,299.00" cannot be added, so no billing or credit totals are possible until it is a number
df["billed_amount"] = (
    df["billed_amount"].astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .str.strip()
)
df["billed_amount"] = pd.to_numeric(df["billed_amount"], errors="coerce")

# Keep negative billed_amount (credits)
# Reason: Negative values are real SLA credits the company issued when it missed the
# deadline. We keeo negatives so we can measure the cost of slow service.
print("Credit tickets by priority:")
print(df[df["billed_amount"] < 0]["priority"].value_counts())   # only High and Critical

# Investigate invalid resolution_hours
# Reason: describe() showed a maximum of 9999 hours (over a year) while most of
# tickets were fixed within 12.6 hours. Look at the extreme values first, then decide.
print(df["resolution_hours"].describe())
print("\nLongest resolution times:")
print(df["resolution_hours"].sort_values(ascending=False).head(8).tolist())

# The real maximum is about 148 hours, so 9999 clearly ouliner.9999 is like a placeholder someone typed, 
# not a real repair time. It inflates the average fix time (about 16.6 hours with it vs 10.6 without), 
# which would overstate how slow service is. Set it to NaN instead of deleting the row so the ticket still has 
# valid billing, category and credit data. Also pandas ignores NaN when it calculates averages.
mean_before = df["resolution_hours"].mean()
placeholder_count = (df["resolution_hours"] == 9999).sum()
df["resolution_hours"] = df["resolution_hours"].replace(9999, np.nan)
print("Placeholder 9999 values set to missing:", placeholder_count)
print(f"Average resolution hours: {mean_before:.1f} before, {df['resolution_hours'].mean():.1f} after")

# Zero hours kept on purpose because they are valid fix times. Their billing is real, and no hours are negative.
print("Tickets with 0 hours (kept):", (df["resolution_hours"] == 0).sum())
print("Negative hours (should be 0):", (df["resolution_hours"] < 0).sum())

# Leave missing satisfaction blank
# Reason: filling in scores would invent client opinions. 
print("Missing satisfaction (left blank):", df["satisfaction"].isna().sum())

# Check satisfaction stays on the 1-5 scale. 
# Reason: a score such as 0 or 9 would distort the Question 2 averages
print("Satisfaction values:", sorted(df["satisfaction"].dropna().unique()))

# Final clean shape
print("Clean shape:", df.shape)
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# ===================================================================
#  3. Derived Columns - 
# ===================================================================
# is_credit marks tickets that missed the deadline (negative billed_amount)
df["is_credit"] = df["billed_amount"] < 0
df["month"] = df["opened_date"].dt.month
df["weekday"] = df["opened_date"].dt.day_name()


# ===================================================================
#  4. Descriptive Summary - 
# ===================================================================
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTickets by category:")
print(df["category"].value_counts())
print("\nTotal credit dollars:", abs(df.loc[df["is_credit"], "billed_amount"].sum()).round(2))

# ===================================================================
# 5. Business Question 1
# ===================================================================
# [State your question in a comment]
# [Your analysis code here]
# [Your chart code here — with title, axis labels, savefig, show]
# [Write a one-sentence finding in a comment]

# ===================================================================
# 6. Business Question 2
# ===================================================================
# [State your question]
# [Analysis + chart]

# ===================================================================
# 7. Business Question 3
# ===================================================================
# [State your question]
# [Analysis + chart]

# ===================================================================
# 8. Business Question 4
# ===================================================================

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")