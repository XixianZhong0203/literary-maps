"""Build character vectors, measure projection distortion, and export offline HTML."""
import html
import csv
import json
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from umap import UMAP
from overlap import evaluate_overlap
from pipeline import ROOT, DATA, MODEL, cache_path, load, load_selection, save

def normalize(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norm < 1e-12): raise ValueError('Cannot normalize zero vector')
    return x/norm

DATA.mkdir(exist_ok=True)
selection = load_selection()
passages={r['id']:r for r in selection['passages']}
vectors={}
for pid,r in passages.items():
    path=cache_path(r['text'])
    if not path.exists(): raise RuntimeError(f'Missing real embedding: {pid}. Complete embed stage first.')
    vectors[pid]=np.array(load(path)['response']['embedding']['values'],dtype=float)
names=[n for n,ids in selection['memberships'].items() if ids]
X=np.vstack([normalize(normalize(np.vstack([vectors[p] for p in selection['memberships'][n]])).mean(axis=0)) for n in names])
np.savez_compressed(DATA/'vectors.npz',passage_ids=list(vectors),passage_vectors=np.vstack(list(vectors.values())),character_names=names,character_vectors=X)
save(DATA/'character_vectors.json',[{'name':n,'dimension':X.shape[1],'passage_ids':selection['memberships'][n],'chapters':sorted({passages[p]['chapter'] for p in selection['memberships'][n]}),'vector':X[i].tolist()} for i,n in enumerate(names)])
save(DATA/'passage_vectors.json',[{'id':p,'vector':v.tolist()} for p,v in vectors.items()])
similarity=X@X.T
np.savetxt(DATA/'cosine_similarity.csv',similarity,delimiter=',',header=','.join(names),comments='')
with (DATA/'cosine_similarity_labeled.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['character']+names)
    for n,row in zip(names,similarity): writer.writerow([n]+row.tolist())
high_dist=np.maximum(0,1-similarity)
np.fill_diagonal(high_dist,0)
k=min(3,max(1,(len(names)-1)//4))
def neighbors(dist):
    dist=dist.copy()
    np.fill_diagonal(dist,np.inf)
    return np.argsort(dist,axis=1,kind='stable')[:,:k]
high_nn=neighbors(high_dist)
overlap = evaluate_overlap(names, selection["memberships"], vectors, similarity, k)
pca=PCA(n_components=3,svd_solver='full')
Y=pca.fit_transform(X)
umap=UMAP(n_components=3,n_neighbors=min(5,len(names)-1),min_dist=0.2,metric='cosine',random_state=42,n_jobs=1,compatibility_layout=True)
U=umap.fit_transform(X)
# Radial projection of centered PCA coordinates is not a spherical embedding.
S=normalize(Y)
layouts={'PCA':Y,'UMAP':U,'PCA radial sphere':S}
metrics={}
for method,coords in layouts.items():
    dist=squareform(pdist(coords))
    nn=neighbors(dist)
    scores=[len(set(high_nn[i])&set(nn[i]))/k for i in range(len(names))]
    pairs=np.triu_indices(len(names),1)
    per_character=[]
    for i,n in enumerate(names):
        shared={names[j]:sorted(set(selection['memberships'][n])&set(selection['memberships'][names[j]])) for j in high_nn[i]}
        per_character.append({'name':n,'retention':scores[i],'high_dim_neighbors':[{'name':names[j],'cosine':float(similarity[i,j]),'shared_passages':shared[names[j]]} for j in high_nn[i]],'projected_neighbors':[names[j] for j in nn[i]],'lost':[names[j] for j in high_nn[i] if j not in nn[i]],'introduced':[names[j] for j in nn[i] if j not in high_nn[i]]})
    metrics[method]={'k':k,'mean_neighbor_retention':float(np.mean(scores)),'trustworthiness':float(trustworthiness(X,coords,n_neighbors=k,metric='cosine')),'pairwise_distance_spearman':float(spearmanr(high_dist[pairs],dist[pairs]).statistic),'per_character':per_character}
save(DATA/'analysis.json',{'model':MODEL,'dimension':X.shape[1],'n_characters':len(names),'pca_explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'metrics':metrics,'evidence_overlap':overlap,'coordinates':{m:c.tolist() for m,c in layouts.items()},'character_order':names,'tie_note':'Exact distance ties use roster order; shared evidence can create identical or nearly identical vectors.'})

evidence={n:[passages[p] for p in selection['memberships'][n]] for n in names}
fig=go.Figure()
for index,(method,c) in enumerate(layouts.items()):
    custom=[[n,len(evidence[n]),','.join(str(v) for v in sorted({p['chapter'] for p in evidence[n]}))] for n in names]
    fig.add_trace(go.Scatter3d(x=c[:,0],y=c[:,1],z=c[:,2],mode='markers+text',text=names,textposition='top center',customdata=custom,marker={'size':6,'color':list(range(len(names))),'colorscale':'Turbo'},name=method,visible=index==0,hovertemplate='%{customdata[0]}<br>Evidence: %{customdata[1]} passages<br>Chapters: %{customdata[2]}<extra></extra>'))
buttons=[{'label':m,'method':'update','args':[{'visible':[i==j for j in range(len(layouts))]},{'title':m+' — click a character to inspect evidence'}]} for i,m in enumerate(layouts)]
fig.update_layout(title='PCA — click a character to inspect evidence',height=720,updatemenus=[{'buttons':buttons,'direction':'down'}],scene={'xaxis_title':'Coordinate 1','yaxis_title':'Coordinate 2','zaxis_title':'Coordinate 3','aspectmode':'data'},margin={'l':0,'r':0,'t':90,'b':0})
javascript='''
const evidence = EVIDENCE;
const plot = document.getElementById('{plot_id}');
plot.on('plotly_click', event => {
 const name = event.points[0].customdata[0];
 const panel = document.getElementById('evidence');
 panel.replaceChildren();
 const heading = document.createElement('h2'); heading.textContent=name; panel.append(heading);
 for (const p of evidence[name]) {
  const h=document.createElement('h3'); h.textContent=`${p.id} — Chapter ${p.chapter}, paragraph ${p.paragraph}`;
  const text=document.createElement('p'); text.textContent=p.text;
  const source=document.createElement('small'); source.textContent=p.source;
  panel.append(h,text,source);
 }
});
'''.replace('EVIDENCE',json.dumps(evidence,ensure_ascii=False).replace('</','<\\/'))
plot=pio.to_html(fig,include_plotlyjs=True,full_html=False,post_script=javascript)
table='<table><tr><th>Layout</th><th>Neighbor retention, k='+str(k)+'</th><th>Trustworthiness</th><th>Distance rank correlation</th></tr>'
for m,v in metrics.items(): table+=f'<tr><td>{html.escape(m)}</td><td>{v["mean_neighbor_retention"]:.1%}</td><td>{v["trustworthiness"]:.3f}</td><td>{v["pairwise_distance_spearman"]:.3f}</td></tr>'
table+='</table>'
all_evidence=''.join('<details><summary>'+html.escape(n)+'</summary>'+''.join('<h4>'+p['id']+'</h4><p>'+html.escape(p['text'])+'</p>' for p in evidence[n])+'</details>' for n in names)
page = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Wonderland Character Embeddings</title>
<style>
body {{ font: 16px/1.6 system-ui; margin: 24px auto; max-width: 1400px;
       padding: 0 20px; color: #172b4d; }}
table {{ border-collapse: collapse; }}
td, th {{ border: 1px solid #ccd; padding: 8px; }}
#evidence {{ padding: 20px; background: #f1f5fb; }}
small {{ overflow-wrap: anywhere; }}
summary {{ cursor: pointer; }}
</style>
<h1>Wonderland Character Embeddings</h1>
<p>Explore {len(names)} characters from {len(passages)} selected passages.
   Drag to rotate, scroll to zoom, and select a character to read its evidence.
   Use the layout menu to compare PCA, UMAP, and radial PCA.</p>
<p>Distance reflects the selected evidence. Characters can share passages,
   and short evidence sets yield less stable comparisons. In this pilot,
   {overlap["top_k_sharing"]} of {overlap["top_k_total"]} original-space
   neighbor links join characters who share a passage.</p>
{table}
{plot}
<section id="evidence">Select a character or open its evidence below.</section>
<h2>Evidence by character</h2>
{all_evidence}
</html>
"""
(ROOT / 'alice_3d.html').write_text(page, encoding='utf-8')

coverage = sorted({row['chapter'] for row in passages.values()})
lines = [
    '# Wonderland Character Embeddings',
    '',
    f'Model: `{MODEL}`. Dimension: {X.shape[1]}.',
    f'{len(passages)} selected passages for {len(names)} characters.',
    f'Chapters covered: {", ".join(map(str, coverage))}.',
    '',
    '## Projection evaluation',
    '',
    f'The high-dimensional reference uses cosine distance and k = {k}.',
    'Projected neighborhoods use Euclidean distance.',
    f'The first three PCA components explain {sum(pca.explained_variance_ratio_):.1%} of the variance.',
    '',
    '| Layout | Neighbor retention | Trustworthiness | Distance rank correlation |',
    '| --- | ---: | ---: | ---: |',
]
for method, values in metrics.items():
    lines.append(
        f'| {method} | {values["mean_neighbor_retention"]:.1%} | '
        f'{values["trustworthiness"]:.3f} | {values["pairwise_distance_spearman"]:.3f} |'
    )
lines.extend(['', '## Evidence overlap', '', 'Exact Jaccard ties use roster order.', '',
              '```json', json.dumps(overlap, indent=2), '```',
              '', '## Evidence by character', ''])
for name in names:
    line = ', '.join(row['id'] for row in evidence[name])
    lines.append(f'- {name}: {line}')

log = DATA / 'api_usage.jsonl'
if log.is_file():
    events = [json.loads(line) for line in log.read_text().splitlines()]
    successful = sum(
        event['http_status'] == 200 and event['endpoint'].endswith(':embedContent')
        for event in events
    )
    lines.extend(['', '## Local API log', '', f'Logged successful embedding requests: {successful}.'])

(ROOT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({
    'dimension': X.shape[1],
    'evidence_overlap': overlap,
    'pca_variance': float(sum(pca.explained_variance_ratio_)),
    'metrics': {
        method: {key: value for key, value in data.items() if key != 'per_character'}
        for method, data in metrics.items()
    },
}, indent=2))
