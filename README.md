# AI Explanations, Trust Calibration and Appropriate Reliance

Anonymised data and analysis code for the study "The Effects of AI Explanations and Confidence Information on Students' Trust Calibration and Appropriate Reliance in Academic Decision-Making".

## Files
- `trial_level_clean.csv`: 1,752 trials from 146 participants (one row per participant and trial).
- `run_analysis.py`: reproduces the non-parametric tests from the CSV.
- `analysis.py`: the original pipeline and test functions. Its own entry point reads the raw survey export, which is not shared.
- `logistic_participant_split.py`: supplementary logistic regression (split by participant) and Figures 3, 15, 16.
- `mixed_model.R`: mixed-effects models (R, lme4).
- `confusion_matrix.csv`, `logistic_model_coefficients.csv`: logistic regression outputs.

## Columns
`participant_id` (sequential code, not linked to identity), `trial` (1-12), `subject`, `explanation` (Yes/No), `ai_correct`, `ai_confidence` (%), `initial_answer`, `own_confidence` (1-7), `final_answer`, `final_correct`, `trust_rating` (1-7), `followed_ai`, `reliance`, `ai_usage_frequency`.

## How to run
    pip install -r requirements.txt
    python run_analysis.py
    python logistic_participant_split.py
    Rscript mixed_model.R      # needs install.packages("lme4")

## Privacy
Timestamps and background details (age group, education level, department) have been removed.
