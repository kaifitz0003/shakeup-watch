import os, glob, json, zipfile, subprocess, datetime as dt
import numpy as np
import pandas as pd
import lightgbm as lgb

FEATS       = json.load(open('features.json'))
TEAM_FEATS  = json.load(open('team_features.json'))
CAL         = json.load(open('team_calibration.json'))
whole_model = lgb.Booster(model_file='model_Shakeup.txt')
team_model  = lgb.Booster(model_file='team_model.txt')
hist = pd.read_csv('app_data.csv', index_col=0)
L    = pd.read_csv('live_comps.csv', index_col=0)

# Skip competitions without a normal hidden test set (analytics, games, agents)
SKIP = ['NFL Big Data Bowl', 'Pokémon', 'Generalist Gaming Agent', 'Agent Harness']
L = L[~L['Title'].str.contains('|'.join(SKIP))]

NICE = {'lb_pct': 'Public LB %', 'max_daily_subs': 'Max daily subs', 'log_data_bytes': 'Dataset size',
        'kernels_only': 'Code competition', 'is_research': 'Research comp', 'higher_is_better': 'Higher is better',
        'snap_log_teams': 'Number of teams', 'snap_log_subs_per_team': 'Subs per team',
        'snap_bunching': 'Top-10 bunching', 'snap_top10pct_ties': 'Ties in top 10%'}
now = dt.datetime.now()
now_utc = pd.Timestamp.now(tz='UTC').tz_convert(None)

def calibrate(p):
    return np.interp(p, CAL['x'], CAL['y'])

def level(col, val):
    pct = (hist[col].dropna() < val).mean() * 100
    return '{} ({}th pct)'.format('HIGH' if pct >= 80 else 'MEDIUM' if pct >= 50 else 'LOW', round(pct))

comp_rows, team_rows = [], []
for cid_, c in L.iterrows():
    slug = c['Slug']; d = f'lb/{slug}'
    os.makedirs(d, exist_ok=True)
    r = subprocess.run(['kaggle', 'competitions', 'leaderboard', slug, '--download', '-p', d],
                       capture_output=True, text=True)
    for z in glob.glob(f'{d}/*.zip'):
        zipfile.ZipFile(z).extractall(d)
    csvs = sorted(glob.glob(f'{d}/*.csv'), key=os.path.getmtime)
    if not csvs:
        print(f'SKIP {c["Title"]}: {(r.stderr or r.stdout).strip()[:200]}'); continue

    lb = pd.read_csv(csvs[-1])
    lb['ScoreNum'] = pd.to_numeric(lb['Score'], errors='coerce')
    lb = lb.dropna(subset=['ScoreNum'])
    lb['S'] = lb['ScoreNum'] if c['higher_is_better'] == 1 else -lb['ScoreNum']   # higher = better
    lb = lb.sort_values('S', ascending=False).reset_index(drop=True)
    n = len(lb)
    if n < 20:
        print(f'SKIP {c["Title"]}: only {n} teams'); continue
    s = lb['S'].values
    top_n = max(10, n // 10)
    top_s, field = s[:top_n], s[0] - s[n // 2]

    # ---------- Competition-level inputs ----------
    f = {k: c[k] for k in FEATS if k in c.index}
    f['snap_log_teams'] = np.log(n)
    f['snap_log_subs_per_team'] = np.log(lb['SubmissionCount'].sum() / n)
    f['snap_bunching'] = (s[0] - s[9]) / field if field > 0 else np.nan
    f['snap_top10pct_ties'] = 1 - len(np.unique(top_s)) / len(top_s)
    xc = pd.DataFrame([f]).reindex(columns=FEATS).astype(float)

    # ---------- Per-team inputs for the top 10% (same as in training) ----------
    lb['rank'] = lb['S'].rank(ascending=False, method='min')
    tops = lb[lb['rank'] <= top_n].copy()
    spread = s[0] - np.median(s)
    spread = spread if spread > 0 else np.nan
    tops['rel_rank'] = tops['rank'] / top_n
    tops['gap_to_cut'] = (tops['S'] - tops['S'].min()) / spread
    tops['gap_to_first'] = (s[0] - tops['S']) / spread
    tops['log_tie_size'] = np.log(tops.groupby('S')['S'].transform('size'))
    tops['log_subs_rel'] = np.log(tops['SubmissionCount'] / lb['SubmissionCount'].median())
    last = pd.to_datetime(tops['LastSubmissionDate'], errors='coerce', utc=True).dt.tz_convert(None)
    tops['days_idle'] = (now_utc - last).dt.days
    for k in FEATS:
        tops[k] = f.get(k, np.nan)
    p_stay = calibrate(team_model.predict(tops.reindex(columns=TEAM_FEATS).astype(float)))

    # ---------- Competition risk + reasons ----------
    risk10 = 1 - p_stay.mean()
    pall = whole_model.predict(xc)[0]
    contrib = whole_model.predict(xc, pred_contrib=True)[0][:-1]
    reasons = '; '.join(f"{NICE.get(FEATS[i], FEATS[i])} {'↑' if contrib[i] > 0 else '↓'}"
                        for i in np.argsort(-np.abs(contrib))[:3])
    deadline = pd.to_datetime(c['DeadlineDate'])
    stamp = now.strftime('%Y-%m-%d %H:%M')
    comp_rows.append({'measured_at': stamp, 'Title': c['Title'], 'Slug': slug, 'deadline': deadline.date(),
                      'days_left': (deadline - now).days, 'teams': n,
                      'top10_risk': level('pred_Shakeup10', risk10), 'whole_risk': level('pred_Shakeup', pall),
                      'pred_top10': round(risk10, 4), 'pred_whole': round(pall, 4), 'reasons': reasons})

    tt = tops[['rank', 'TeamName', 'Score']].copy()
    tt.insert(0, 'Slug', slug); tt.insert(0, 'Title', c['Title']); tt.insert(0, 'measured_at', stamp)
    tt['p_stay'] = np.round(p_stay, 3)
    tt['chance_stay_top10'] = (p_stay * 100).round().astype(int).astype(str) + '%'
    team_rows.append(tt)

if comp_rows:
    out = pd.DataFrame(comp_rows).sort_values('days_left')
    out.to_csv('live_forecasts.csv', index=False)
    out.to_csv('forecast_log_v2.csv', mode='a', index=False, header=not os.path.exists('forecast_log_v2.csv'))
    teams = pd.concat(team_rows)
    teams.to_csv('live_teams.csv', index=False)
    teams.to_csv('live_teams_log.csv', mode='a', index=False, header=not os.path.exists('live_teams_log.csv'))
    print(out[['Title', 'days_left', 'top10_risk', 'whole_risk', 'reasons']].to_string(index=False))
    print('\nTop 5 teams per competition, chance to stay in the top 10%:')
    print(teams.groupby('Title').head(5)[['Title', 'rank', 'TeamName', 'chance_stay_top10']].to_string(index=False))
else:
    print('No forecasts made. Check the SKIP messages above.')