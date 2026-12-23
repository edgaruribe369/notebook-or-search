"""Looked at afterwards: what makes the later question so good?  The test of later.py once more, with a second word search written from scratch, and with three versions of the later question:
as in the paper (last message of the person, what the agent said and ran in its last three calls), the same without commands and paths, and the last message of the person alone.
Usage: later_words.py pi-web tm-pi-extensions tm-pi-for-excel tm-pine-of-glass tm-pinet      writes data/later_words.npy and data/later_words.json"""
import os, sys, re, json
sys.path.insert(0,'code')
import numpy as np
from needs import project, words
from miss import looks
TOK=re.compile(r'[a-z0-9]+')
class BM:                                                   # my own BM25 on a growing list
    def __init__(s,texts):
        s.post={}; s.L=[]
        for i,t in enumerate(texts):
            w=TOK.findall(t.lower()); s.L.append(len(w))
            c={}
            for x in w: c[x]=c.get(x,0)+1
            for x,k in c.items(): s.post.setdefault(x,([],[]))[0].append(i); s.post[x][1].append(k)
        s.post={k:(np.array(a),np.array(b,float)) for k,(a,b) in s.post.items()}; s.L=np.array(s.L,float); s.c=np.r_[0,np.cumsum(s.L)]
    def score(s,q,N,k1=1.2,b=.75):
        a=np.zeros(N); av=max(s.c[N]/N,1)
        for w in set(TOK.findall(q.lower())):
            if w not in s.post: continue
            i,f=s.post[w]; e=np.searchsorted(i,N)
            if e: i,f=i[:e],f[:e]; a[i]+=np.log(1+(N-e+.5)/(e+.5))*f*(k1+1)/(f+k1*(1-b+b*s.L[i]/av))
        return a
def endshare(r,N,lo=.25):
    u=(r-.5)/N; return min(np.mean(u>1-y)/y for y in np.arange(lo,1.0001,.01))
OUT=[]
for z,name in enumerate(sys.argv[1:]):
    S=project(name); no,keys,rows={},[],[]
    for j,s in enumerate(S):
        N=len(keys)
        for k,(i,how,top) in s['used'].items():
            if k in no: rows.append((j,N,i,no[k],k))
        for k in s['used']:
            if k not in no: no[k]=len(keys); keys.append(k)
    W=BM([words(k) for k in keys]); rng=np.random.default_rng(7)
    for j,N,i,x,k in rows:
        if N<20: continue
        s=S[j]; person=[p for q,p in s['people'] if q<=i][-1:]; last=s['calls'][max(0,i-3):i]; say=[c['say'] for c in last]+[s['calls'][i]['say']]; cmd=[(t['command'] or '')+' '+(t['path'] or '') for c in last for t in c['tools']]
        searched=any(looks(t) for c in last for t in c['tools']); before=any(looks(t) for c in s['calls'][:i] for t in c['tools'])
        base=re.sub(r'\.\w+$','',k.split('/')[-1]).lower(); t=rng.random(N)
        def at(q): v=W.score(words(q[-4000:]),N); return 1+int(np.sum((v>v[x])|((v==v[x])&(t<t[x]))))
        out=[z,j,N,i,at(s['first'][:4000]),at('\n'.join(person+say[:-1]+cmd+say[-1:])),at('\n'.join(person+say)),at('\n'.join(person)),searched,before,base in '\n'.join(person+say+cmd).lower(),base in '\n'.join(person+say).lower()]
        OUT.append(out)
R=np.array(OUT,float); np.save('data/later_words.npy',R)
N=R[:,2]; print('needs',len(R))
sh=lambda m,c:f"{endshare(R[m,c],N[m]):.2f}"
al=np.ones(len(R),bool)
for lab,m in (('all needs',al),('no search call among the last three calls',R[:,8]==0),('a search call among the last three calls',R[:,8]==1),('no search call before in the whole session',R[:,9]==0),('need shows in the very first call',R[:,3]==0),('need after the first call',R[:,3]>0)):
    print(f"{lab:45s} {m.sum():5d} needs ({m.mean():.2f}) | start {sh(m,4)} | later, as in the paper {sh(m,5)} | later without commands and paths {sh(m,6)} | last message of the person only {sh(m,7)} | hits 20: start {np.mean(R[m,4]<=20):.2f} paper {np.mean(R[m,5]<=20):.2f} without commands {np.mean(R[m,6]<=20):.2f} person only {np.mean(R[m,7]<=20):.2f}")
print('file name stands in the later question: with commands',R[:,10].mean().round(2),'without commands',R[:,11].mean().round(2))

# ranges: whole sessions drawn again
g=R[:,0]*1e5+R[:,1]; ids,ix=np.unique(g,return_inverse=True); rng=np.random.default_rng(4); c=np.bincount(ix); W=[rng.integers(0,len(ids),len(ids)) for _ in range(500)]; Y=np.round(np.arange(.25,1.0001,.01),3); J=dict(needs=len(R),sessions=len(ids),searched_last_three=float((R[:,8]==1).mean()),searched_before=float((R[:,9]==1).mean()))
for k,n in {4:'start',5:'later',6:'without commands',7:'person only'}.items():
    u=(R[:,k]-.5)/N; T=np.array([np.bincount(ix,u>1-y,minlength=len(ids)) for y in Y]); B=[(T[:,w].sum(1)/c[w].sum()/Y).min() for w in W]; J[n]=dict(value=float(endshare(R[:,k],N)),low=float(np.quantile(B,.05)),high=float(np.quantile(B,.95)))
json.dump(J,open('data/later_words.json','w'),indent=1); print(J)
