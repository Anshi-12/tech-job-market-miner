
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from threadpoolctl import threadpool_limits
from statsmodels.tsa.holtwinters import SimpleExpSmoothing

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data/processed'; F=ROOT/'reports/figures'

def community_comparison():
    skills=pd.read_parquet(D/'skills_long.parquet').drop_duplicates(['job_id','skill'])
    clusters=pd.read_parquet(D/'job_clusters.parquet')
    centrality=pd.read_csv(D/'skill_centrality.csv')
    merged=skills.merge(clusters,on='job_id',validate='many_to_one').merge(centrality[['skill','community']],on='skill',validate='many_to_one')
    counts=merged.groupby(['cluster_name','community'])['job_id'].nunique().unstack(fill_value=0)
    # Each cell counts distinct postings containing at least one community skill.
    denominators=clusters.groupby('cluster_name')['job_id'].nunique()
    coverage=counts.div(denominators,axis=0)*100
    coverage.to_csv(D/'community_role_comparison.csv')
    sizes=centrality.groupby('community').size()
    major=[c for c in coverage.columns if sizes.get(c,0)>1]
    ax=coverage[major].plot(kind='bar',figsize=(15,7),width=.85)
    ax.set_ylabel('Postings in role containing community skill (%)'); ax.set_xlabel('Role cluster')
    ax.set_title('Louvain skill communities versus job role clusters')
    plt.xticks(rotation=30,ha='right'); plt.tight_layout(); plt.savefig(F/'community_role_comparison.png',dpi=180); plt.close()
    print('Community/role comparison:',coverage.shape,flush=True)
    return coverage

def clustering_comparison():
    embeddings=np.load(D/'embeddings.npy'); rng=np.random.default_rng(42)
    X=embeddings[rng.choice(len(embeddings),6000,replace=False)]
    start=time.perf_counter()
    with threadpool_limits(limits=2):
        labels=HDBSCAN(min_cluster_size=15,min_samples=2,metric='euclidean',n_jobs=2).fit_predict(X)
    mask=labels>=0; k=len(np.unique(labels[mask]))
    result={'Algorithm':'HDBSCAN (tuned 15/2)','Clusters':k,'Noise (%)':100*(~mask).mean(),'Runtime (s)':time.perf_counter()-start,'Silhouette':np.nan,'Davies-Bouldin':np.nan,'Calinski-Harabasz':np.nan}
    if 2<=k<mask.sum():
        result.update({'Silhouette':silhouette_score(X[mask],labels[mask],sample_size=min(2000,mask.sum()),random_state=42),'Davies-Bouldin':davies_bouldin_score(X[mask],labels[mask]),'Calinski-Harabasz':calinski_harabasz_score(X[mask],labels[mask])})
    table=pd.read_csv(D/'clustering_comparison.csv'); table=table[table.Algorithm!=result['Algorithm']]
    table=pd.concat([table,pd.DataFrame([result])],ignore_index=True); table.to_csv(D/'clustering_comparison.csv',index=False)
    pd.read_parquet(D/'job_clusters.parquet').to_csv(D/'clusters.csv',index=False)
    print('HDBSCAN tuned:',result,flush=True)
    return table

def top20_forecasts():
    jobs=pd.read_parquet(D/'postings_clean.parquet',columns=['job_id','listed_date'])
    jobs['date']=pd.to_datetime(jobs.listed_date,errors='coerce',utc=True).dt.tz_localize(None).dt.normalize()
    jobs=jobs.dropna(subset=['date'])
    skills=pd.read_parquet(D/'skills_long.parquet')[['job_id','skill']].drop_duplicates()
    dated=skills.merge(jobs[['job_id','date']],on='job_id',validate='many_to_one')
    top=dated.skill.value_counts().head(20).index.tolist()
    dated['week']=dated.date.dt.to_period('W-SUN').astype(str)
    jobs['week']=jobs.date.dt.to_period('W-SUN').astype(str)
    weekly=pd.crosstab(dated.week,dated.skill).reindex(index=sorted(jobs.week.unique()),columns=top,fill_value=0)
    weekly.index.name='week'; weekly.to_csv(D/'weekly_top20_skill_counts.csv')
    coverage=jobs.groupby('week').agg(observed_days=('date','nunique'),postings=('job_id','nunique'))
    coverage.to_csv(D/'weekly_top20_coverage.csv')
    ax=weekly.T.plot(kind='bar',figsize=(16,7)); ax.set_ylabel('Distinct postings mentioning skill'); ax.set_title('Top 20 skills: observed weekly posting counts'); plt.xticks(rotation=45,ha='right'); plt.tight_layout(); plt.savefig(F/'weekly_top20_skill_counts.png',dpi=180); plt.close()
    # Forecast observed weekly counts: only 3 weeks, boundary weeks are partial.
    # Fixed alpha avoids fitting a smoothing parameter on a tiny training set.
    # Hold out last observed week; no claim of reliable weekly prediction.
    def smooth(y):
        return SimpleExpSmoothing(np.asarray(y,dtype=float),initialization_method='known',initial_level=float(y[0])).fit(smoothing_level=.5,optimized=False)
    rows=[]
    for skill in top:
        y=weekly[skill].to_numpy(dtype=float); assert len(y)>=3
        pred=float(smooth(y[:-1]).forecast(1)[0]); naive=float(y[-2])
        rows.append({'skill':skill,'holdout_actual':y[-1],'naive_holdout':naive,'smoothing_holdout':pred,'naive_mae':abs(y[-1]-naive),'smoothing_mae':abs(y[-1]-pred),'naive_next_week':y[-1],'smoothing_next_week':float(smooth(y).forecast(1)[0]),'alpha':.5})
    results=pd.DataFrame(rows); results.to_csv(D/'weekly_top20_forecast_evaluation.csv',index=False)
    # Daily observed posting demand rates: exclude boundary days, don't assume missing days are zero.
    inner=jobs[(jobs.date>jobs.date.min())&(jobs.date<jobs.date.max())]
    totals=inner.groupby('date').job_id.nunique().sort_index()
    daily=dated[dated.date.isin(totals.index)]
    matrix=pd.crosstab(daily.date,daily.skill).reindex(index=totals.index,columns=top,fill_value=0).div(totals,axis=0)*100
    evaluations=[]; forecasts=[]
    for skill in top:
        y=matrix[skill].to_numpy(); train,test=y[:-3],y[-3:]
        pred=smooth(train).forecast(len(test)); naive=np.repeat(train[-1],len(test))
        evaluations.append({'skill':skill,'naive_mae':np.abs(test-naive).mean(),'smoothing_mae':np.abs(test-pred).mean(),'holdout_observations':len(test)})
        forecasts.append({'skill':skill,'next_observed_day_naive_pct':y[-1],'next_observed_day_smoothing_pct':float(smooth(y).forecast(1)[0])})
    pd.DataFrame(evaluations).to_csv(D/'top20_daily_smoothing_evaluation.csv',index=False)
    pd.DataFrame(forecasts).to_csv(D/'top20_daily_smoothing_forecast.csv',index=False)
    ax=results.set_index('skill')[['naive_mae','smoothing_mae']].plot(kind='bar',figsize=(16,7)); ax.set_ylabel('Absolute error in held-out weekly count'); ax.set_title('Naive versus exponential smoothing (one held-out week; partial coverage)'); plt.xticks(rotation=45,ha='right'); plt.tight_layout(); plt.savefig(F/'top20_smoothing_evaluation.png',dpi=180); plt.close()
    print('Top-20 weekly counts and exponential smoothing:',weekly.shape,'; daily observations:',len(matrix),flush=True)
    return results

def cost_comparison():
    summary=json.loads((D/'distillation_summary.json').read_text())
    rows=[{'method':'Keyword extraction','API calls':'None','input_tokens':0,'output_tokens':0,'API cost':'$0; local compute not priced'}, {'method':'Distilled student','API calls':'None at inference','input_tokens':0,'output_tokens':0,'API cost':'$0 at inference; teacher labeling and local training separate'}, {'method':'Gemini teacher','API calls':'Remote inference','input_tokens':summary['evaluation_input_tokens'],'output_tokens':summary['evaluation_output_tokens'],'API cost':'Free tier if eligible; paid cost = input tokens * input rate / 1M + output tokens * output rate / 1M; actual billing unverified'}]
    table=pd.DataFrame(rows); table.to_csv(D/'distillation_cost_comparison.csv',index=False); print(table.to_string(index=False)); return table

if __name__=='__main__':
    community_comparison(); clustering_comparison(); top20_forecasts(); cost_comparison()
