"""Reproduce the non-parametric results from the anonymised trial-level file.
Usage: python run_analysis.py   (needs analysis.py and trial_level_clean.csv in this folder)
"""
import pandas as pd
import analysis as a

df = pd.read_csv("trial_level_clean.csv")
print("Participants:", df.participant_id.nunique(), " Trials:", len(df))
print((pd.crosstab(df.explanation, df.reliance, normalize="index") * 100).round(1).to_string())
a.primary_analysis(df)
a.accuracy_analysis(df)
a.exploratory_analysis(df)
