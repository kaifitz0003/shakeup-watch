import os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
import streamlit as st

st.set_page_config(page_title='Shake-up Watch', layout='centered')

@st.cache_data
def load():
    df = pd.read_csv('app_data.csv', index_col=0)
    feats = json.load(open('features.json'))
    acc = json.load(open('accuracy.json')) if os.path.exists('accuracy.json') else None
    return df, feats, acc

df, FEATS, ACC = load()
whole_model = lgb.Booster(model_file='model_Shakeup.txt')
NICE = {'lb_pct': 'Public leaderboard %', 'max_daily_subs': 'Max daily submissions',
        'log_data_bytes': 'Dataset size (log)', 'kernels_only': 'Code competition',
        'is_research': 'Research competition', 'higher_is_better': 'Higher score is better',
        'snap_log_teams': 'Number of teams (log)', 'snap_log_subs_per_team': 'Submissions per team (log)',
        'snap_bunching': 'Top-10 bunching', 'snap_top10pct_ties': 'Ties in public top 10%'}

def level(col, val):
    if pd.isna(val):
        return None, None
    pct = (df[col].dropna() < val).mean() * 100
    return ('HIGH' if pct >= 80 else 'MEDIUM' if pct >= 50 else 'LOW'), pct

st.title('Shake-up Watch')
st.caption('How likely is a Kaggle leaderboard to reshuffle when the hidden test set is revealed?')

# ---------- How accurate is it? ----------
if ACC:
    ratio = ACC['cv_high_median'] / ACC['cv_low_median'] if ACC['cv_low_median'] > 0 else float('nan')
    st.warning(
        f"**Experimental, but tested.** On {ACC['n_val_comps']} past competitions the model never saw, "
        f"ones rated HIGH had a median top-10% shake-up about {ratio:.0f}× larger than ones rated LOW. "
        f"Ranking quality (0 = random, 1 = perfect): {ACC['cv_top10_rho']:.2f} on older competitions, "
        f"{ACC['test_top10_rho']:.2f} on 2024–2026 ones. For individual teams, it ranks a team that stays "
        f"in the top 10% above one that drops out {ACC['team_auc_cv'] * 100:.0f}–{ACC['test_team_auc'] * 100:.0f}% "
        f"of the time. Every live forecast is logged and scored, misses included.")

# ---------- Live scorecard ----------
if os.path.exists('scorecard.csv'):
    st.header('Live track record')
    sc = pd.read_csv('scorecard.csv')
    called = sc[sc['call right?'] != '(medium)']
    st.write(f"**HIGH/LOW calls right: {(called['call right?'] == 'yes').sum()} of {len(called)}** "
             f"({len(sc)} scored forecasts in total)")
    st.dataframe(sc[['Title', 'forecast made', 'days before deadline', 'top-10% call',
                     'actual top-10% shake-up', 'actual percentile', 'call right?']], hide_index=True)

# ---------- Live forecasts ----------
if os.path.exists('live_forecasts.csv'):
    st.header('Live forecasts')
    lf = pd.read_csv('live_forecasts.csv')
    st.caption(f"Measured {lf['measured_at'].iloc[0]} from current public leaderboards.")
    st.dataframe(lf[['Title', 'days_left', 'teams', 'top10_risk', 'whole_risk', 'reasons']], hide_index=True)

if os.path.exists('live_teams.csv'):
    st.subheader('Chance each top team stays in the top 10%')
    lt = pd.read_csv('live_teams.csv')
    comp = st.selectbox('Live competition', lt['Title'].unique())
    st.dataframe(lt[lt['Title'] == comp][['rank', 'TeamName', 'Score', 'chance_stay_top10']]
                 .rename(columns={'rank': 'Public rank', 'chance_stay_top10': 'Chance to stay in top 10%'}),
                 hide_index=True)
    st.caption('Based on the public leaderboard when measured. A guide, not a guarantee.')

# ---------- Past competitions ----------
st.header('Past competitions')
choice = st.selectbox('Competition', df.sort_values('DeadlineDate', ascending=False)['Title'])
row = df[df['Title'] == choice].iloc[0]
x = row[FEATS].astype(float).to_frame().T

for col, label in [('pred_Shakeup10', 'Top-10% shake-up risk'), ('pred_Shakeup', 'Whole-leaderboard shake-up risk')]:
    lvl, pct = level(col, row[col])
    if lvl:
        st.subheader(f'{label}: {lvl}')
        st.write(f'Predicted higher than {pct:.0f}% of past competitions.')

st.subheader('Biggest reasons (whole leaderboard)')
contrib = whole_model.predict(x, pred_contrib=True)[0][:-1]
for i in np.argsort(-np.abs(contrib))[:3]:
    st.write(f"- **{NICE.get(FEATS[i], FEATS[i])}** = {x.iloc[0, i]:.3g} → {'raises' if contrib[i] > 0 else 'lowers'} risk")

st.subheader('Most similar past competitions')
Z = ((df[FEATS] - df[FEATS].mean()) / df[FEATS].std()).fillna(0)
dist = ((Z - Z.loc[row.name]) ** 2).sum(axis=1).drop(row.name)
st.dataframe(df.loc[dist.nsmallest(5).index, ['Title', 'Shakeup10']]
             .rename(columns={'Shakeup10': 'Actual top-10% shake-up'}), hide_index=True)

if pd.notna(row['Shakeup10']):
    st.info(f"This competition has ended. Actual top-10% shake-up: {row['Shakeup10']:.3f}. "
            'The ratings above came from models that did not see this competition.')