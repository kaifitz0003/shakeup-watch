# Rebuilds live_comps.csv from today's Meta Kaggle, matching the old file's columns exactly
import glob, os, subprocess
import numpy as np, pandas as pd

old = pd.read_csv('live_comps.csv')
print('Old live_comps.csv columns:', list(old.columns))

for f in glob.glob('Competitions.csv*'):          # force a fresh download (Meta Kaggle updates daily)
    os.remove(f)
subprocess.run(['kaggle', 'datasets', 'download', 'kaggle/meta-kaggle', '-f', 'Competitions.csv', '-p', '.'], check=True)
C = pd.read_csv(sorted(glob.glob('Competitions.csv*'))[0])

flag = lambda s: s.astype(str).str.lower().eq('true').astype(int)
C['Deadline'] = pd.to_datetime(C['DeadlineDate'], errors='coerce')
C = C[C['HostSegmentTitle'].isin(['Featured', 'Research', 'Playground'])
      & (C['LeaderboardPercentage'] > 0) & (C['LeaderboardPercentage'] < 100)
      & (C['Deadline'] > pd.Timestamp.now())].copy()

# every column the old file might use
C['lb_pct'] = C['LeaderboardPercentage']
C['max_daily_subs'] = C['MaxDailySubmissions']
C['log_data_bytes'] = np.log1p(C['TotalCompressedBytes'])
C['kernels_only'] = flag(C['OnlyAllowKernelSubmissions'])
C['is_research'] = (C['HostSegmentTitle'] == 'Research').astype(int)
C['is_playground'] = (C['HostSegmentTitle'] == 'Playground').astype(int)
C['higher_is_better'] = flag(C['EvaluationAlgorithmIsMax'])

missing = [c for c in old.columns if c not in C.columns]
if missing:
    print('STOP: could not rebuild these columns:', missing, '-> use the Colab refresh cell instead.')
else:
    new = C[list(old.columns)].sort_values('Deadline' if 'Deadline' in old.columns else old.columns[0])
    os.replace('live_comps.csv', 'live_comps_old.csv')
    new.to_csv('live_comps.csv', index=False)
    print(f'\nSaved live_comps.csv: {len(new)} live competitions (old file kept as live_comps_old.csv)')
    show = [c for c in ['Title', 'Deadline', 'DeadlineDate'] if c in new.columns]
    print(new[show].to_string(index=False))