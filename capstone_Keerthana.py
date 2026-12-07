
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
# 1. Which ticket category cost the company the most in credits, and was it the same for every client size? 
print("----Business Question 1----")
# Analysis code 
# Setting the client-size groups
sizes = ["Small", "Medium", "Enterprise"]

# Finding tickets that received credits because the ticket missed its requried deadlin. 
# In the data set, credits are recorded as negative ammounts in the billed_amount colume. 
credits = df[df["is_credit"]].copy()
credits["credit_dollars"] = credits["billed_amount"].abs()

# Calculating total credits for each ticket category where groupby("category") first organizes the credit records according
# to their ticket category. Then, .sum() adds together all the credit amounts within each category. Then .reindex() makes 
# sure all the ticket categories from the original dataset are included in the results. If a category has no credits, it is
#  given a value of zero. Finally, .sort_values(ascending=False) places the categories in order from the largest credit total
#  to the smallest.
by_category = (credits.groupby("category")["credit_dollars"].sum()
               .reindex(df["category"].unique(), fill_value=0)
               .sort_values(ascending=False))
total_credits = by_category.sum()
print("Credit dollars by category:")
print(by_category.round(2))
print(f"Total credit dollars: ${total_credits:,.2f}")

# Share of all credits
share = (by_category / total_credits * 100).round(1)
print("\nShare of all credits (%):")
print(share)

# Checking the credit rate for urgent tickets. 
urgent = df[df["priority"].isin(["High", "Critical"])]
credit_rate_by_cat = (urgent.groupby("category")["is_credit"].mean() * 100).round(1)
print("\nCredit rate by category (% of High + Critical tickets that got a credit):")
print(credit_rate_by_cat.sort_values(ascending=False))

# Separating credit ammounts by client size where the pivot_table() funtion creates a table which makes it easier to compare these 
# 2 pieces of information. aggfunc="sum" tells Python to add the credit amounts together, the fill_value=0 fills emptys combinations 
# with zero instead of leaving them blank. The .reindex() line makes sure the categories and client sizes show in the same order used earlier. 
# Finally, the print() statement displays the table with amounts rounded to two decimal places.
by_size = credits.pivot_table(index="category", columns="client_size",
                              values="credit_dollars", aggfunc="sum", fill_value=0)
by_size = by_size.reindex(index=by_category.index, columns=sizes, fill_value=0)
print("\nCredit dollars by category and client size:")
print(by_size.round(2))

# This allows finding the most expensive category for each client size. The for lopp repeat the same calculation 3 times. 
# Each time, by_size[size] looks at the credit amounts for the selected client size. .idxmax() finds the category with the 
# highest credit amount in that column. Fianlly, the finding are printed. 
for size in sizes:
    top_cat = by_size[size].idxmax()
    print(f"Top category for {size} clients: {top_cat} "
          f"(${by_size.loc[top_cat, size]:,.2f}, "
          f"{by_size.loc[top_cat, size] / by_size[size].sum() * 100:.1f}% of that size's credits)")

# Identifying the overall highest-credit category by using the earlier by_category results and baecause of that by_category.index[0] 
# selects the name of the category at the top of the list. The next line displays that category's name, its total credit dollars, and 
# its percentage of all credits
top = by_category.index[0]
print(f"\n{top} cost the most: ${by_category.iloc[0]:,.2f}, {share.iloc[0]}% of all credits.")

# Chart code here — with title, axis labels, savefig, show
plot_data = by_size.iloc[::-1]
left = np.zeros(len(plot_data))

plt.figure(figsize=(10, 6))
for size, color in zip(sizes, ["#A7C7E7", "#F4B183", "#A8CDB5"]):
    plt.barh(plot_data.index, plot_data[size], left=left, color=color,
             label=size, edgecolor="white")
    left += plot_data[size].values
for i, total in enumerate(plot_data.sum(axis=1)):
    plt.text(total + 400, i, f"${total:,.0f}", va="center")
plt.title("Credit Dollars by Ticket Category and Client Size")
plt.xlabel("Credit Dollars Issued for Missed Deadlines ($)")
plt.ylabel("Ticket Category")
plt.xlim(0, plot_data.sum(axis=1).max() * 1.15)
plt.legend(title="Client Size", loc="lower right")
plt.tight_layout()
plt.savefig("charts/q1_credits_by_category.png", dpi=150, bbox_inches="tight")  
plt.show()
plt.close()

# One-sentence finding 
# Network tickets had the highest credit cost at $40,000, accounting for 35% of all credits.
# However, Security tickets had the highest credit rate, showing that the category with the 
# greatest total cost was not necessarily the category most likely to receive credits.

# ===================================================================
# 6. Business Question 2
# ===================================================================
# 2. How much lower is client satisfaction when the company misses a deadline? 
print("----Business Question 2----")

# Analysis code 
# Checking how many customers skipped the satisfaction surve. Where the urgent.groupby("is_credit") separates High and Critical tickets
# into two groups. The two groups are tickets where the deadline was met (False) and tickets where the deadline was missed (True). 
# Then, ["satisfaction"] selects the satisfaction column because that's the information being checked. The .apply(lambda s: s.isna().mean() * 100)
# part checks each group for missing satisfaction ratings. It calculates the percentage of tickets that have no survey answer. 
# Fianlly, print() shows the renamed groups to "Deadline met" and "Deadline missed" so they're easier to understand
skipped = (urgent.groupby("is_credit")["satisfaction"].apply(lambda s: s.isna().mean() * 100)).round(1)
print("Share of High + Critical tickets with no survey answer (%):")
print(skipped.rename({False: "Deadline met", True: "Deadline missed"}))

# Removing tickets without satisfaction ratings where new dataset called urgent_scored that contains only High and Critical tickets with an actual 
# satisfaction rating. The .dropna(subset=["satisfaction"]) function removes rows where the satisfaction value is missing.
urgent_scored = urgent.dropna(subset=["satisfaction"])
q2 = urgent_scored.groupby("is_credit")["satisfaction"].agg(["mean", "count"])
met_avg, met_n = q2.loc[False, "mean"], int(q2.loc[False, "count"])
missed_avg, missed_n = q2.loc[True, "mean"], int(q2.loc[True, "count"])
gap = met_avg - missed_avg
print("\nAverage satisfaction (1-5), High + Critical tickets:")

# Calculating average satisfaction ("mean") and the number of responses ("count")
print(q2.rename({False: "Deadline met", True: "Deadline missed"}).round(2))
print(f"Gap: {gap:.2f} points lower when the deadline is missed ({gap / met_avg * 100:.1f}% lower)")

# Groups High and Critical tickets by priority and deadline status, then calculates the average satisfaction score ("mean") and number 
# of survey responses ("count") for each group to compare how missed deadlines affect customer satisfaction at each priority level.
print("\nBy priority:")
print(urgent_scored.groupby(["priority", "is_credit"])["satisfaction"].agg(["mean", "count"]).round(2))

# Chart code here — with title, axis labels, savefig, show
plt.figure(figsize=(7, 5))
bars = plt.bar(["Deadline Met", "Deadline Missed"], [met_avg, missed_avg],
               color=["#A7C7E7", "#F4B183",], width=0.5)
for bar, avg, n in zip(bars, [met_avg, missed_avg], [met_n, missed_n]):
    plt.text(bar.get_x() + bar.get_width() / 2, avg + 0.05,
             f"{avg:.2f}\n(n = {n:,})", ha="center")
plt.title("Average Client Satisfaction: High and Critical Tickets")
plt.xlabel("Ticket Outcome")
plt.ylabel("Average Satisfaction Score (1 = low, 5 = high)")
plt.ylim(1, 5)
plt.tight_layout()
plt.savefig("charts/q2_satisfaction_deadline.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# One-sentence finding 
# High and Critical tickets that missed deadlines had an average satisfaction score of 3.57/5, compared with 4.49/5 
# for tickets that met deadlines, representing a 0.92-point (20.5%) decrease across 632 missed-deadline and 414 met-deadline 
# survey responses.

# ===================================================================
# 7. Business Question 3
# ===================================================================
# 3. How did ticket volume change from month to month, and which month was furthest above the average? 
print("----Business Question 3----")

# Analysis code
# Ckecking how many years are included in the dataset using the .dt.year funtion where it extracts the year from each date in the 
# opened_date column, while .value_counts() counts how many tickets belong to each year
print("Tickets by year (should be one year):")
print(df["opened_date"].dt.year.value_counts())

# Calculating the number of tickets opened per month.
# .dropna() - removes records that do not have a month
# .astype(int) - converts the month values into whole numbers.
# .value_counts() - counts how many tickets belong to each month
# The .reindex(range(1, 13), fill_value=0) makes sure all 12 months appear in the results, even if a month has no tickets, in which case 
# it receives a value of zero. .sort_index() arranges the months from January to December.
monthly = (df["month"].dropna().astype(int).value_counts()
           .reindex(range(1, 13), fill_value=0).sort_index())
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Calculating month-to-month changes by creating a table showing the number of tickets each month and how the ticket volume changed compared
# with the previous month using pd.DataFrame(). 
# "tickets" - shows the total number of tickets for each month.
# .diff() - calculates the difference in ticket numbers compared with the previous month.
# .pct_change() - calculates the percentage increase or decrease in tickets compared with the previous month.
# Then the data is converted by X100 and rounding it to one decimal place. 
# Fianlly, change.index = months replaces the numerical month labels with month abbreviations and this is printed. 
change = pd.DataFrame({"tickets": monthly,
                       "change": monthly.diff(),
                       "pct_change": (monthly.pct_change() * 100).round(1)})
change.index = months
print("\nTickets per month and month-to-month change:")
print(change)

# Finding the month with the largest percentage increase.
steepest = change["pct_change"].idxmax()
print(f"Steepest jump: {steepest}, up {change['pct_change'].max():.1f}% from the month before.")

# Finding the month furthest above the monthly average. .idxmax() finds the month number with the most tickets.
# .max() retrieves the highest ticket count. .mean() calculates the average number of tickets across all 12 months. 
# The pct_above calculation compares the highest monthly ticket count with the average and converts the difference into a percentage.
peak_month = monthly.idxmax()
pct_above = (monthly.max() - monthly.mean()) / monthly.mean() * 100
print(f"{months[peak_month - 1]} was the peak with {monthly.max()} tickets, "
      f"{pct_above:.1f}% above the monthly average of {monthly.mean():.1f}.")

# Checking which ticket category contributed to the increase and then displaying the category responsible for the largest increase
by_month_cat = pd.crosstab(df["month"], df["category"])
before = by_month_cat.loc[peak_month - 1]
at_peak = by_month_cat.loc[peak_month]
driver = (at_peak - before).sort_values(ascending=False)
print(f"\nChange in tickets by category, {months[peak_month - 2]} to {months[peak_month - 1]}:")
print(driver)
print(f"Biggest increase: {driver.index[0]} (+{driver.iloc[0]:.0f} tickets).")

# Checking whether deadline misses increased with ticket volume by using urgent.groupby("month") which separates the urgent tickets by 
# the month they were opened, and ["is_credit"].mean() calculates the percentage that received credits because True is treated as 1 and False as 0.
credit_rate_month = (urgent.groupby("month")["is_credit"].mean() * 100).round(1)
credit_rate_month.index = [months[int(m) - 1] for m in credit_rate_month.index]
print("\nCredit rate by month (% of High + Critical tickets):")
print(credit_rate_month)


# Chart code here — with title, axis labels, savefig, show
plt.figure(figsize=(10, 5))
plt.plot(months, monthly.values, marker="o", color="#A7C7E7")
plt.axhline(monthly.mean(), color="gray", linestyle="--", label=f"Monthly average ({monthly.mean():.0f})")
plt.scatter(months[peak_month - 1], monthly.max(), color="#F4B183", s=150, zorder=3)
plt.annotate(f"{months[peak_month - 1]}: {monthly.max()} tickets\n({pct_above:.0f}% above average)",
             (months[peak_month - 1], monthly.max()), xytext=(-110, -5),
             textcoords="offset points")
plt.title("Tickets Opened per Month, 2025")
plt.xlabel("Month Opened")
plt.ylabel("Number of Tickets")
plt.ylim(0, monthly.max() * 1.15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("charts/q3_monthly_tickets.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()

# One-sentence finding 
# Ticket volume stayed relatively stable from January to August, averaging around 390 tickets, before surging to 568 in September 
# (39% above the 408 monthly average), then declining through December to 378 tickets.

# ===================================================================
# 8. SAVE CLEAN DATA 
# ===================================================================
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")