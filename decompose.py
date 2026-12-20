# Splits the CASMI "31.8% stayed" into: removed in verification / passed before deadline / dropped at private reveal
import glob, subprocess
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

# 1. Get Teams.csv + Competitions.csv from Meta Kaggle (only if not already here)
for f in ['Teams.csv', 'Competitions.csv']:
    if not glob.glob(f + '*'):
        subprocess.run(['kaggle', 'datasets', 'download', 'kaggle/meta-kaggle', '-f', f, '-p', '.'], check=True)
read = lambda f: pd.read_csv(sorted(glob.glob(f + '*'))[0])

comps = read('Competitions.csv')
casmi = comps[comps['Slug'].str.contains('casmi26', case=False, na=False)].iloc[0]
T = read('Teams.csv')
T = T[(T['CompetitionId'] == casmi['Id']) & (T['PrivateLeaderboardRank'] > 0)]
N = len(T); K = int(0.1 * N)
print(f"{casmi['Title']}: {N} verified teams, top 10% = rank <= {K}")

# 2. The forecast cohort (public top 10% when the forecast was made)
L = pd.read_csv('live_teams_log.csv')
L = L[L['Slug'].str.contains('casmi', case=False, na=False)]
when = L['measured_at'].max(); L = L[L['measured_at'] == when].copy()
print(f'Forecast cohort measured at {when}: {len(L)} teams')

# 3. Match by team name (names are mostly unique; duplicates are reported)
dupes = T['TeamName'].duplicated(keep=False).sum()
F = T.drop_duplicates('TeamName').set_index('TeamName')[['PublicLeaderboardRank', 'PrivateLeaderboardRank']]
L = L.join(F, on='TeamName')
L['found'] = L['PrivateLeaderboardRank'].notna()
L['final_pub_top'] = L['PublicLeaderboardRank'] <= K
L['priv_top'] = L['PrivateLeaderboardRank'] <= K

n = len(L); m = L['found'].sum()
a = (L['found'] & ~L['final_pub_top']).sum()
b = (L['final_pub_top'] & ~L['priv_top']).sum()
c = (L['final_pub_top'] & L['priv_top']).sum()
d = (L['found'] & ~L['final_pub_top'] & L['priv_top']).sum()
print(f'\n(duplicate team names in verified board: {dupes})')
print(f'Not on verified board (removed/renamed):    {n-m:5d}  ({(n-m)/n:.1%})')
print(f'Passed on public board before deadline:     {a:5d}  ({a/n:.1%})')
print(f'In final public top 10%, dropped on private:{b:5d}  ({b/n:.1%})')
print(f'In final public top 10%, stayed on private: {c:5d}  ({c/n:.1%})')
print(f'Out of final public top 10% but private top:{d:5d}  ({d/n:.1%})')
print(f'\nStayed (private top 10%), all cohort:      {L["priv_top"].mean():.1%}  <- the 31.8%-style number')
print(f'Stayed, only teams still on verified board: {L.loc[L["found"], "priv_top"].mean():.1%}')
print(f'Of cohort teams in FINAL public top 10%, stayed on private: {c/max(b+c,1):.1%}  (compare Georgy: 61.9% for all)')

M = L[L['found']]
p = M['chance_stay_top10'] if 'chance_stay_top10' in M else M['p_stay']
p = pd.to_numeric(p.astype(str).str.rstrip('%'), errors='coerce'); p = p / 100 if p.max() > 1 else p
print(f'\nAmong verified teams: predicted stay {p.mean():.1%}, AUC {roc_auc_score(M["priv_top"], p):.3f}')
L[['TeamName', 'rank', 'PublicLeaderboardRank', 'PrivateLeaderboardRank']].to_csv('casmi_cohort.csv', index=False)
print('Saved casmi_cohort.csv (team names + ranks only)')