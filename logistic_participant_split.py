# pip install pandas numpy scikit-learn matplotlib
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

d = pd.read_csv("trial_level_clean.csv")
X = pd.DataFrame({
    "AI recommendation correct": d.ai_correct.astype(int),
    "Explanation present": (d.explanation == "Yes").astype(int),
    "Displayed AI confidence": d.ai_confidence,
    "AI usage frequency": d.ai_usage_frequency.str.split().str[0].map(
        {"Rarely": 1, "Sometimes": 2, "Often": 3, "Daily": 4}),
    "Own confidence": d.own_confidence,
})
y = d.followed_ai.astype(int)
train, test = next(GroupShuffleSplit(1, test_size=0.25, random_state=42).split(X, y, d.participant_id))
m = LogisticRegression(max_iter=1000).fit(X.iloc[train], y.iloc[train])
pred = m.predict(X.iloc[test])
cm = confusion_matrix(y.iloc[test], pred)
print("Participants train/test:", d.participant_id.iloc[train].nunique(), d.participant_id.iloc[test].nunique())
print("Test trials:", len(test), " Accuracy:", round(accuracy_score(y.iloc[test], pred), 3))
print(cm)
print(classification_report(y.iloc[test], pred, target_names=["Rejected AI", "Followed AI"]))
odds = np.exp(m.coef_[0])
print(pd.DataFrame({"coefficient": m.coef_[0].round(3), "odds_ratio": odds.round(2)}, index=X.columns))

# New Figure 15 (odds ratios)
plt.figure(figsize=(8, 4.5))
plt.barh(X.columns, odds); plt.xscale("log"); plt.axvline(1, color="gray", ls="--")
plt.xlabel("Odds ratio (log scale)"); plt.tight_layout(); plt.savefig("fig15_odds_ratios.png", dpi=300); plt.close()
# New Figure 16 (confusion matrix)
plt.figure(figsize=(5, 4.5)); plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                 color="white" if cm[i, j] > cm.max()/2 else "black")
plt.xticks([0, 1], ["Predicted:\nRejected AI", "Predicted:\nFollowed AI"])
plt.yticks([0, 1], ["Actual:\nRejected AI", "Actual:\nFollowed AI"])
plt.tight_layout(); plt.savefig("fig16_confusion_matrix.png", dpi=300); plt.close()

# New Figure 3 (screening)
plt.figure(figsize=(6, 4))
plt.pie([146, 6], labels=["Completed all 12 trials\n(n = 146)", "Screened out\n(n = 6)"], autopct="%1.1f%%")
plt.tight_layout(); plt.savefig("fig3_screening.png", dpi=300); plt.close()
