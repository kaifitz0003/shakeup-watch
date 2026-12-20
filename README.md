# Shake-up Watch

Shake-up Watch forecasts, before the deadline, how likely a Kaggle leaderboard is to reshuffle
when the hidden test set is revealed — and each top team's chance of staying in the top 10%.
**Try it:** https://shakeup-watch.streamlit.app/
**Research notebook:** https://www.kaggle.com/code/blocrite/when-do-kaggle-leaderboards-shake-up
## Why it matters

During a Kaggle competition, the public leaderboard scores only part of the test set. The final
ranking uses the hidden rest. Sometimes the before and after rankings are simular. More often, 
the top of the board reshuffles completely (a "shake-up"), causing many top scorers on the public 
leaderboard to fall significantly on the private final leaderboard. 
Competitors can see their own validation scores, but not how noisy everyone else's position is. 
Shake-up Watch estimates that from the leaderboard itself.

## What it does

- Rates each running competition's **top-10% shake-up risk** as LOW / MEDIUM / HIGH
- Gives every team in the public top 10% a **chance of staying in the top 10%** at the end
- Shows the top reasons behind each rating
- Logs every forecast with a date and scores it after the deadline, misses included

## How it works

- **Data:** [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) — about 500 past
  Featured, Research, Recruitment, and Playground competitions and ~77,000 top-10% team records.
- **Snapshot:** for each past competition, the public leaderboard is rebuilt as it looked
  **7 days before the deadline**, using displayed (rounded) scores, exactly like a live leaderboard.
- **Team model:** a LightGBM classifier predicts whether each top-10% team will still be in the
  top 10% at the end. Inputs: score margin above the top-10% line (relative to the field's spread),
  rank, ties, submission count, days since last submission, and competition settings.
- **Competition risk:** the expected share of top-10% teams that drop out.
- **Calibration:** probabilities are adjusted so that "70%" means about 70%, using predictions on
  competitions each model did not see.

Shake-up is measured as in jtrotman's notebook (BreakfastPirate's metric): the average of
|private rank − public rank| ÷ number of teams, here for teams in the public top 10%.

## How accurate is it?

All results below come from competitions the model **did not see during training**. The model
was chosen with rules set before looking at results, and the 2024–2026 test was checked once.

| Measure | Older competitions | 2024–2026 |
|---|---|---|
| Competition risk ranking (Spearman; 0 = random, 1 = perfect) | 0.42 | 0.58 |
| Team ranking: stayer ranked above dropper (AUC) | 0.80 | 0.85 |

![Median shake-up by risk rating](risk_groups.png)

Across 256 past competitions, ones rated HIGH had a median top-10% shake-up about **9× larger**
than ones rated LOW (0.065 vs 0.008).

![Predicted vs actual chance of staying](calibration.png)

**Honest note:** most of the team-level skill comes from one input — how far a team's score is
above the top-10% line compared with the field's spread. That alone reaches an AUC of 0.80–0.82.
The model adds calibrated probabilities and competition-level context on top.
### Live track record

**CASMI 2026** (forecast 1.6 days before the deadline, before the Dec 12 recalibration):
rated **HIGH** risk (96th percentile). Actual top-10% shake-up: 0.069, about 3× the historical
median (73rd percentile) — **call correct**. Team level: AUC 0.72; 31.8% of the forecast cohort
ended in the private top 10% vs 26.6% predicted. That low number came mostly from one giant tie:
1,012 teams shared the exact score sitting on the top-10% line, and only about 300 could fit inside
it. For the 421 teams clearly above the line, 61% kept a private top-10% place, matching the 61.9%
for all final public top-10% teams. Thanks to Georgy Mamarin for prompting this check.
## Key findings

1. **Score margin matters more than rank.** Rank alone reaches an AUC of only 0.63–0.72;
   score margin relative to the field reaches 0.80–0.82.
2. **Exact ties at the top are a strong warning sign.** They were the strongest single
   competition-level signal of top-10% shake-up.
3. **Ties largely come from copied notebooks.** Where Meta Kaggle records the source notebook,
   tied top-10% teams shared an original
