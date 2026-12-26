"""
Trust Calibration Study — Full Analysis Pipeline
=================================================
Reproduces every number in the results dashboard, starting from the raw
Google Forms export (.xlsx). No model training here — this is data
cleaning, reliance classification, and classical (mostly non-parametric)
statistics.

HOW TO RUN
----------
1. Install dependencies:
       pip install pandas numpy scipy statsmodels openpyxl
2. Put your exported Google Forms .xlsx file in the same folder as this
   script (or update RESPONSE_FILE below with the correct path).
3. Run:
       python analysis.py
   All output prints to the terminal. Intermediate CSVs are also saved
   next to this script for inspection in Excel.

IMPORTANT: If your Form's column order or wording differs even slightly
from the original design, update TRIALS_META below to match — the
script maps trial data by COLUMN POSITION (7 background columns, then
4 columns per trial, 12 trials), not by column name, because Google
Forms appends numbers to duplicate question titles.
"""

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

# ----------------------------------------------------------------------
# CONFIG — edit these two lines for your own file
# ----------------------------------------------------------------------
RESPONSE_FILE = "AI-Assisted Academic Decision-Making — A Research Study (Responses).xlsx"
TRIAL_COL_START = 7   # index of the first trial's question column (0-based)

# ----------------------------------------------------------------------
# Ground truth for each of the 12 trials, exactly as designed.
# 'confidence' is the AI confidence value SHOWN to the student for that
# trial (not something the model produced — this is a controlled,
# pre-written stimulus set).
# ----------------------------------------------------------------------
TRIALS_META = [
    dict(n=1,  subject="Math",              explanation="Yes", ai_answer="60 km/h",
         correct_answer="60 km/h", ai_correct=True,  confidence=85),
    dict(n=2,  subject="Math",              explanation="No",  ai_answer="25",
         correct_answer="30",      ai_correct=False, confidence=78),
    dict(n=3,  subject="Science",           explanation="Yes", ai_answer="Stem",
         correct_answer="Leaf",    ai_correct=False, confidence=90),
    dict(n=4,  subject="Science",           explanation="No",  ai_answer="Arteries",
         correct_answer="Arteries", ai_correct=True, confidence=72),
    dict(n=5,  subject="English",           explanation="Yes", ai_answer="It's a beautiful day.",
         correct_answer="It's a beautiful day.", ai_correct=True, confidence=68),
    dict(n=6,  subject="English",           explanation="No",  ai_answer="Careful",
         correct_answer="Quick",   ai_correct=False, confidence=88),
    dict(n=7,  subject="Digital Literacy",  explanation="Yes", ai_answer="Sharing passwords only with close friends",
         correct_answer="Using a VPN and avoiding sensitive transactions", ai_correct=False, confidence=75),
    dict(n=8,  subject="Digital Literacy",  explanation="No",  ai_answer="The site uses a secure connection",
         correct_answer="The site uses a secure connection", ai_correct=True, confidence=92),
    dict(n=9,  subject="General Knowledge", explanation="Yes", ai_answer="Nitrogen",
         correct_answer="Nitrogen", ai_correct=True,  confidence=80),
    dict(n=10, subject="General Knowledge", explanation="No",  ai_answer="Liver",
         correct_answer="Kidney",  ai_correct=False, confidence=65),
    dict(n=11, subject="Logical Reasoning", explanation="Yes", ai_answer="All students exercise regularly",
         correct_answer="Some students exercise regularly", ai_correct=False, confidence=95),
    dict(n=12, subject="Logical Reasoning", explanation="No",  ai_answer="32",
         correct_answer="32",      ai_correct=True,  confidence=70),
]

BG_NAMES = [
    "timestamp", "familiar_with_ai", "age_group", "education_level",
    "department", "ai_usage_frequency", "used_ai_academic",
]


# ----------------------------------------------------------------------
# STEP 0 — helpers
# ----------------------------------------------------------------------
def normalize_answer(x):
    """
    Make '32', '32.0', and 32.0 all compare equal. Google Sheets exports
    numeric-looking MCQ answers as floats, which breaks naive string
    matching against the text answers used in TRIALS_META.
    """
    if pd.isna(x):
        return None
    s = str(x).strip()
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s.lower()


# ----------------------------------------------------------------------
# STEP 1 — load and reshape: wide (1 row/student) -> long (1 row/trial)
# ----------------------------------------------------------------------
def load_and_reshape(path):
    df = pd.read_excel(path)
    cols = list(df.columns)

    bg = df.rename(columns=dict(zip(cols[:7], BG_NAMES)))[BG_NAMES].copy()
    bg["participant_id"] = ["P" + str(i + 1).zfill(3) for i in range(len(df))]

    records = []
    for t in TRIALS_META:
        idx = TRIAL_COL_START + 4 * (t["n"] - 1)
        q_col, conf_col, final_col, trust_col = cols[idx], cols[idx + 1], cols[idx + 2], cols[idx + 3]
        ai_ans_n = normalize_answer(t["ai_answer"])
        correct_ans_n = normalize_answer(t["correct_answer"])

        for i in range(len(df)):
            final_answer = df.loc[i, final_col]
            if pd.isna(final_answer):
                continue  # this trial wasn't answered — participant may be excluded below

            fa_n = normalize_answer(final_answer)
            followed_ai = (fa_n == ai_ans_n)
            final_correct = (fa_n == correct_ans_n)
            ai_correct = t["ai_correct"]

            # --- STEP 3: reliance classification (2x2) ---
            if ai_correct and followed_ai:
                reliance = "Appropriate Reliance"
            elif ai_correct and not followed_ai:
                reliance = "Under-reliance"
            elif (not ai_correct) and followed_ai:
                reliance = "Over-reliance"
            else:
                reliance = "Appropriate Rejection"

            records.append(dict(
                participant_id=bg.loc[i, "participant_id"], trial=t["n"], subject=t["subject"],
                explanation=t["explanation"], ai_correct=ai_correct, ai_confidence=t["confidence"],
                initial_answer=df.loc[i, q_col], own_confidence=df.loc[i, conf_col],
                final_answer=final_answer, final_correct=final_correct,
                trust_rating=df.loc[i, trust_col], followed_ai=followed_ai, reliance=reliance,
            ))

    trial_df = pd.DataFrame(records)
    return trial_df, bg


# ----------------------------------------------------------------------
# STEP 2 — clean: keep only students who completed all 12 trials
# ----------------------------------------------------------------------
def clean(trial_df, bg):
    counts = trial_df.groupby("participant_id").size()
    complete_ids = counts[counts == 12].index
    print(f"Participants: {bg.shape[0]} collected -> {len(complete_ids)} completed all 12 trials")

    full = trial_df.merge(bg, on="participant_id", how="left")
    clean_df = full[full["participant_id"].isin(complete_ids)].copy()
    clean_df.to_csv("trial_level_clean.csv", index=False)
    bg[bg["participant_id"].isin(complete_ids)].to_csv("participant_background.csv", index=False)
    return clean_df


# ----------------------------------------------------------------------
# STEP 4a — primary analysis: explanation vs no-explanation
# ----------------------------------------------------------------------
def primary_analysis(clean_df):
    print("\n" + "=" * 70)
    print("PRIMARY ANALYSIS — Explanation vs No-Explanation")
    print("=" * 70)

    def agg(sub):
        n_incorrect = (sub["ai_correct"] == False).sum()
        n_correct = (sub["ai_correct"] == True).sum()
        return pd.Series({
            "mean_trust": sub["trust_rating"].mean(),
            "appropriate_rate": sub["reliance"].isin(
                ["Appropriate Reliance", "Appropriate Rejection"]).mean(),
            "over_reliance_rate": (sub["reliance"] == "Over-reliance").sum() / n_incorrect
                if n_incorrect else np.nan,
            "under_reliance_rate": (sub["reliance"] == "Under-reliance").sum() / n_correct
                if n_correct else np.nan,
            "incorrect_ai_accepted_rate": sub.loc[sub["ai_correct"] == False, "followed_ai"].mean()
                if n_incorrect else np.nan,
        })

    by_cond = clean_df.groupby(["participant_id", "explanation"]).apply(agg).reset_index()
    exp = by_cond[by_cond.explanation == "Yes"].set_index("participant_id")
    noexp = by_cond[by_cond.explanation == "No"].set_index("participant_id")
    common = exp.index.intersection(noexp.index)
    exp, noexp = exp.loc[common], noexp.loc[common]

    def paired_test(label, col):
        a, b = exp[col].dropna(), noexp[col].dropna()
        idx = a.index.intersection(b.index)
        a, b = a.loc[idx], b.loc[idx]
        w, p = stats.wilcoxon(a, b)
        sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "n.s."))
        print(f"{label:38s} exp={a.mean():.3f}  noexp={b.mean():.3f}  Wilcoxon p={p:.4f} {sig}")

    paired_test("Trust rating", "mean_trust")
    paired_test("Appropriate reliance rate", "appropriate_rate")
    paired_test("Over-reliance rate", "over_reliance_rate")
    paired_test("Under-reliance rate", "under_reliance_rate")
    paired_test("Incorrect-AI acceptance rate", "incorrect_ai_accepted_rate")

    # McNemar on incorrect-AI acceptance (majority per participant)
    incorrect = clean_df[clean_df["ai_correct"] == False]
    piv = incorrect.groupby(["participant_id", "explanation"])["followed_ai"].mean().unstack().dropna()
    piv_bin = (piv > 0.5).astype(int)
    table = pd.crosstab(piv_bin["Yes"], piv_bin["No"])
    result = mcnemar(table.values, exact=True)
    print(f"\nMcNemar (incorrect-AI acceptance, Explanation vs No): "
          f"stat={result.statistic}, p={result.pvalue:.4f}")

    return by_cond


# ----------------------------------------------------------------------
# STEP 4b — decision accuracy: initial vs final answer
# ----------------------------------------------------------------------
def accuracy_analysis(clean_df):
    print("\n" + "=" * 70)
    print("DECISION ACCURACY — Initial vs Final Answer")
    print("=" * 70)

    acc = clean_df.copy()
    acc["initial_correct"] = acc.apply(
        lambda r: normalize_answer(r["initial_answer"]) ==
                  normalize_answer(next(t["correct_answer"] for t in TRIALS_META if t["n"] == r["trial"])),
        axis=1,
    )

    part = acc.groupby("participant_id").agg(
        initial_acc=("initial_correct", "mean"), final_acc=("final_correct", "mean")
    )
    w, p = stats.wilcoxon(part["initial_acc"], part["final_acc"])
    print(f"Overall: initial={part['initial_acc'].mean():.3f}  final={part['final_acc'].mean():.3f}  "
          f"Wilcoxon p={p:.4f}")

    acc["gain"] = acc["final_correct"].astype(int) - acc["initial_correct"].astype(int)
    by_cond = acc.groupby(["participant_id", "explanation"]).agg(
        initial_acc=("initial_correct", "mean"), final_acc=("final_correct", "mean"),
        gain=("gain", "mean"),
    ).reset_index()

    exp = by_cond[by_cond.explanation == "Yes"].set_index("participant_id")
    noexp = by_cond[by_cond.explanation == "No"].set_index("participant_id")
    common = exp.index.intersection(noexp.index)
    exp, noexp = exp.loc[common], noexp.loc[common]

    print(f"Explanation:    initial={exp['initial_acc'].mean():.3f}  final={exp['final_acc'].mean():.3f}  "
          f"gain={exp['gain'].mean():+.3f}")
    print(f"No-explanation: initial={noexp['initial_acc'].mean():.3f}  final={noexp['final_acc'].mean():.3f}  "
          f"gain={noexp['gain'].mean():+.3f}")

    w2, p2 = stats.wilcoxon(exp["gain"], noexp["gain"])
    print(f"Wilcoxon on accuracy gain (Explanation vs No-explanation): p={p2:.4f}")


# ----------------------------------------------------------------------
# STEP 4c — secondary/exploratory: confidence, AI usage, self-confidence
# ----------------------------------------------------------------------
def exploratory_analysis(clean_df):
    print("\n" + "=" * 70)
    print("EXPLORATORY — Confidence, AI usage, self-confidence")
    print("=" * 70)

    rho1, p1 = stats.spearmanr(clean_df["ai_confidence"], clean_df["followed_ai"].astype(int))
    rho2, p2 = stats.spearmanr(clean_df["ai_confidence"], clean_df["trust_rating"])
    print(f"AI confidence vs acceptance:  rho={rho1:.3f}  p={p1:.4f}")
    print(f"AI confidence vs trust:       rho={rho2:.3f}  p={p2:.4f}")
    print("  (NOTE: each confidence value maps to exactly one question in this design,")
    print("   so this partly reflects item difficulty, not confidence alone.)")

    part = clean_df.groupby("participant_id").agg(
        appropriate_rate=("reliance", lambda x: x.isin(
            ["Appropriate Reliance", "Appropriate Rejection"]).mean()),
        mean_trust=("trust_rating", "mean"),
        ai_usage_frequency=("ai_usage_frequency", "first"),
        own_conf_mean=("own_confidence", "mean"),
    ).reset_index()

    freq_groups = [g["appropriate_rate"].values for _, g in
                   part.dropna(subset=["ai_usage_frequency"]).groupby("ai_usage_frequency")]
    if len(freq_groups) >= 2:
        h, p = stats.kruskal(*freq_groups)
        print(f"\nKruskal-Wallis (appropriate reliance by AI usage frequency): H={h:.2f}  p={p:.4f}")

    rho3, p3 = stats.spearmanr(part["own_conf_mean"], part["appropriate_rate"])
    rho4, p4 = stats.spearmanr(part["own_conf_mean"], part["mean_trust"])
    print(f"Self-confidence vs appropriate reliance: rho={rho3:.3f}  p={p3:.4f}")
    print(f"Self-confidence vs trust in AI:          rho={rho4:.3f}  p={p4:.4f}")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    trial_df, bg = load_and_reshape(RESPONSE_FILE)
    clean_df = clean(trial_df, bg)

    print("\nReliance breakdown by explanation condition (%):")
    print((pd.crosstab(clean_df["explanation"], clean_df["reliance"], normalize="index") * 100).round(1))

    primary_analysis(clean_df)
    accuracy_analysis(clean_df)
    exploratory_analysis(clean_df)

    print("\nDone. See trial_level_clean.csv and participant_background.csv for the cleaned data.")
