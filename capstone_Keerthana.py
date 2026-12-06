
"""
ISM2411 Capstone — IT Help Desk Analysis
Author: Keerthana Pallela

Data: 12/6/2026
"""
# ===================================================================
#  Business Questions - 
# ===================================================================
# 1. Which ticket category cost the company the most in credits, and was it the same for every client size? 

# 2. How much lower is client satisfaction when the company misses a deadline? 

# 3. How did ticket volume change from month to month, and which month was furthest above the average? 

# 4. How do Enterprise clients differ from Small clients in average bill per ticket and credit rate? 

# ===================================================================
#  AI Disclosure: 
# ===================================================================


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===================================================================
#  1. Load
# ===================================================================

DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv("data/capstone_it_helpdesk.csv")   # your dataset's file name
print("Raw shape:", df.shape)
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

