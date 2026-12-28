"""CSSD 601 practical work. Run: python exam_work.py (see README)."""
from pathlib import Path
import math, time, json, csv, os, sys, heapq, random, itertools, subprocess, platform
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, integrate, stats
ROOT=Path(__file__).resolve().parent
FIG=ROOT/'figures'
FIG.mkdir(exist_ok=True)
RNG=np.random.default_rng(2627500039)
def timed(f):
    t=time.perf_counter(); v=f(); return v,time.perf_counter()-t
FIG_NAMES={1:'q1_matmul',2:'q2_conditioning',3:'q3_convergence',4:'q4_sensitivity',5:'q5_metrics',6:'q6_network',7:'q7_parallel',8:'q8_scaling',9:'q9_results',10:'q10_dynamics'}
def savefig(n):
    plt.tight_layout(); plt.savefig(FIG/(FIG_NAMES.get(n, f'q{n}')+'.png'),dpi=145); plt.close()
def plotsetup():
    plt.rcParams.update({'axes.grid':True,'grid.alpha':.23,'font.size':9,'figure.figsize':(8,4.4)})
plotsetup()

# Q1
def multiply(A,B):
    n,m,p=len(A),len(B),len(B[0])
    if not n or len(A[0])!=m: raise ValueError('incompatible dimensions')
    C=[[0.0]*p for _ in range(n)]
    for i in range(n):
        for j in range(p):
            s=0.0
            for k in range(m): s+=A[i][k]*B[k][j]
            C[i][j]=s
    return C
def q1():
    rows=[]
    for n in [50,100,200,500]:
        a=RNG.random((n,n)); b=RNG.random((n,n))
        al,bl=a.tolist(),b.tolist()
        c,t=timed(lambda:multiply(al,bl))
        d,u=timed(lambda:a@b)
        err=float(np.max(np.abs(np.asarray(c)-d))/np.max(np.abs(d)))
        rows.append(dict(n=n,loops=t,numpy=u,relative_difference=err,speedup=t/u))
    df=pd.DataFrame(rows); plt.loglog(df.n,df.loops,'o-',label='Python loops'); plt.loglog(df.n,df.numpy,'o-',label='NumPy'); plt.xlabel('Matrix dimension'); plt.ylabel('Seconds'); plt.legend(); savefig(1)
    return rows

# Q2
def gaussian(A,b):
    M=np.column_stack((np.array(A,dtype=float,copy=True),np.array(b,dtype=float)))
    n=len(b)
    for k in range(n):
        p=k+np.argmax(np.abs(M[k:,k]))
        if M[p,k]==0: raise ValueError('singular matrix')
        if p!=k: M[[k,p]]=M[[p,k]]
        for i in range(k+1,n):
            f=M[i,k]/M[k,k]
            M[i,k:]-=f*M[k,k:]
    x=np.zeros(n)
    for i in range(n-1,-1,-1): x[i]=(M[i,-1]-M[i,i+1:n]@x[i+1:])/M[i,i]
    return x
def q2():
    rows=[]; n=10
    U,_=np.linalg.qr(RNG.normal(size=(n,n))); V,_=np.linalg.qr(RNG.normal(size=(n,n)))
    x=RNG.normal(size=n)
    for target in [3,1e6,1e12,1e15]:
        A=U@np.diag(np.geomspace(1,1/target,n))@V.T; b=A@x
        for name,solver in [('pivot',gaussian),('numpy',np.linalg.solve)]:
            z,t=timed(lambda:solver(A,b))
            rows.append(dict(target=target,condition=float(np.linalg.cond(A)),method=name,solution_error=float(np.linalg.norm(z-x)/np.linalg.norm(x)),residual=float(np.linalg.norm(A@z-b)/np.linalg.norm(b)),seconds=t))
    d=pd.DataFrame(rows)
    for name,g in d.groupby('method'): plt.loglog(g.condition,g.solution_error,'o-',label=name)
    plt.xlabel('Condition number'); plt.ylabel('Relative solution error'); plt.legend(); savefig(2)
    return rows

# Q3
def fun(x): return x**3-2*x-5
def root(method,a,b=None,tol=1e-8,limit=100):
    trace=[]
    x=a; y=b
    if method=='bisection' and fun(x)*fun(y)>0: raise ValueError('bracket must change sign')
    for i in range(limit):
        if method=='bisection':
            z=(x+y)/2
        elif method=='newton':
            den=3*x*x-2
            if abs(den)<1e-14: raise ValueError('zero derivative')
            z=x-fun(x)/den
        else:
            den=fun(y)-fun(x)
            if abs(den)<1e-15: raise ValueError('zero secant slope')
            z=y-fun(y)*(y-x)/den
        trace.append(float(z))
        if abs(fun(z))<tol: return z,trace
        if method=='bisection':
            if fun(x)*fun(z)<=0: y=z
            else: x=z
        elif method=='newton': x=z
        else: x,y=y,z
    raise RuntimeError('iteration limit')
def q3():
    rows=[]
    ref=optimize.brentq(fun,2,3,xtol=1e-14)
    for m,a,b in [('bisection',2,3),('newton',2,None),('secant',2,3)]:
        (z,tr),t=timed(lambda:root(m,a,b))
        rows.append(dict(method=m,root=z,iterations=len(tr),seconds=t,error=abs(z-ref),residual=abs(fun(z))))
        plt.semilogy(range(1,len(tr)+1),np.maximum(np.abs(np.array(tr)-ref),1e-16),'o-',label=m)
    plt.xlabel('Iteration'); plt.ylabel('Absolute root error'); plt.legend(); savefig(3)
    trials=[]
    for m,a,b in [('bisection',0,1),('newton',0,None),('newton',0.82,None),('secant',1,1)]:
        try: z,tr=root(m,a,b); trials.append([m,a,b,z,len(tr)])
        except (ValueError,RuntimeError,OverflowError) as e: trials.append([m,a,b,str(e)])
    return dict(results=rows,initial_value_tests=trials)

# Q4
def q4():
    A=np.array([[2,3,1],[4,2,3],[3,4,2]])
    c=np.array([50,70,40]); rows=[]
    for l,r in [(0,0),(-.2,0),(.2,0),(0,-.2),(0,.2),(-.2,-.2),(.2,.2),(-.2,.2),(.2,-.2)]:
        b=np.array([180*(1+l),240,220*(1+r)])
        lp=optimize.linprog(-c,A_ub=A,b_ub=b,bounds=(0,None),method='highs')
        ip=optimize.milp(-c.astype(float),integrality=np.ones(3),bounds=optimize.Bounds(0,np.inf),constraints=optimize.LinearConstraint(A,-np.inf,b))
        assert lp.success and ip.success
        rows.append(dict(labour_change=l,raw_change=r,continuous=lp.x.tolist(),profit=float(-lp.fun),integer=np.rint(ip.x).astype(int).tolist(),integer_profit=float(-ip.fun),slack=(b-A@lp.x).tolist()))
    plt.bar(range(len(rows)),[r['profit'] for r in rows],label='Continuous'); plt.plot(range(len(rows)),[r['integer_profit'] for r in rows],'ro',label='Integer'); plt.xticks(range(len(rows)),[f"{r['labour_change']:+.0%}/{r['raw_change']:+.0%}" for r in rows],rotation=35); plt.ylabel('Profit (GHS)'); plt.xlabel('Labour / raw material change'); plt.legend(); savefig(4)
    return rows

# Q5
def simulate(seed,c):
    rng=np.random.default_rng(seed); arrivals=np.cumsum(rng.exponential(1/20,400))
    arrivals=arrivals[arrivals<8]; service=rng.exponential(1/12,len(arrivals))
    free=[0.0]*c; heapq.heapify(free); waits=[]; starts=[]; ends=[]
    for a,s in zip(arrivals,service):
        start=max(a,heapq.heappop(free)); end=start+s
        heapq.heappush(free,end); waits.append(start-a); starts.append(start); ends.append(end)
    waits=np.array(waits); starts=np.array(starts); ends=np.array(ends)
    busy=np.sum(np.maximum(0,np.minimum(ends,8)-np.minimum(starts,8)))
    queue_area=np.sum(np.maximum(0,np.minimum(starts,8)-arrivals))
    return [float(waits.mean()*60),float(queue_area/8),float(busy/(8*c)),int(np.sum(ends<=8))]
def q5():
    out=[]
    for c in [2,3,4]:
        a=np.array([simulate(10000+i,c) for i in range(200)])
        mean=a.mean(axis=0); half=stats.t.ppf(.975,len(a)-1)*a.std(axis=0,ddof=1)/np.sqrt(len(a))
        out.append(dict(agents=c,mean=mean.tolist(),ci_half=half.tolist()))
    fig,axs=plt.subplots(2,2,figsize=(8,5))
    for j,ax in enumerate(axs.flat):
        ax.errorbar([2,3,4],[r['mean'][j] for r in out],yerr=[r['ci_half'][j] for r in out],fmt='o-'); ax.set_title(['Wait (min)','Queue length','Utilisation','Completions by 8h'][j]); ax.set_xlabel('Agents')
    savefig(5); return out

# Q6
def dijkstra(g,s):
    dist={v:math.inf for v in g}; dist[s]=0; prev={}; heap=[(0,s)]
    while heap:
        d,u=heapq.heappop(heap)
        if d!=dist[u]: continue
        for v,w in g[u]:
            if w<0: raise ValueError('negative weight')
            if d+w<dist[v]: dist[v]=d+w; prev[v]=u; heapq.heappush(heap,(d+w,v))
    return dist,prev
def bellman(g,s):
    edges=[(u,v,w) for u in g for v,w in g[u]]; d={u:math.inf for u in g}; d[s]=0; p={}
    for _ in range(len(g)-1):
        change=False
        for u,v,w in edges:
            if d[u]+w<d[v]: d[v]=d[u]+w; p[v]=u; change=True
        if not change: break
    if any(d[u]+w<d[v] for u,v,w in edges): raise ValueError('negative cycle')
    return d,p
def makegraph(n,seed):
    r=random.Random(seed); g={i:[] for i in range(n)}
    edges=set()
    for i in range(n-1): edges.add((i,i+1))
    while len(edges)<min(3*n,n*(n-1)//2):
        a,b=sorted(r.sample(range(n),2)); edges.add((a,b))
    for a,b in sorted(edges):
        w=r.randint(10,150); g[a].append((b,w)); g[b].append((a,w))
    return g
def q6():
    import networkx as nx
    g=makegraph(20,71); N=nx.Graph()
    for u in g:
        for v,w in g[u]: N.add_edge(u,v,weight=w)
    d,p=dijkstra(g,0); e,_=bellman(g,0)
    assert d==e==dict(nx.single_source_dijkstra_path_length(N,0))
    target=max(d,key=d.get)
    route=[target]
    while route[-1]!=0: route.append(p[route[-1]])
    route=route[::-1]
    pos=nx.spring_layout(N,seed=42); nx.draw_networkx(N,pos,node_size=280,font_size=8,edge_color='#b9c5d0'); nx.draw_networkx_edges(N,pos,edgelist=list(zip(route,route[1:])),edge_color='#d25332',width=3); plt.axis('off'); savefig(6)
    rows=[]
    for n in [100,200,400,800,1600]:
        h=makegraph(n,71); (a,_),t=timed(lambda:dijkstra(h,0)); (b,_),u=timed(lambda:bellman(h,0)); assert a==b
        rows.append(dict(vertices=n,edges=sum(map(len,h.values()))//2,dijkstra=t,bellman_ford=u))
    return dict(network_vertices=len(g),network_edges=N.number_of_edges(),route=route,distance=d[target],scaling=rows)

# Q7
def isprime(n):
    if n<2: return False
    if n in (2,3): return True
    if n%2==0 or n%3==0: return False
    d=5
    while d*d<=n:
        if n%d==0 or n%(d+2)==0: return False
        d+=6
    return True
def prime_block(bounds):
    a,b=bounds
    return [n for n in range(a,b) if isprime(n)]
def parallel(pool,n):
    cuts=np.linspace(1,n+1,17,dtype=int)
    with pool(max_workers=2) as ex:
        return list(itertools.chain.from_iterable(ex.map(prime_block,zip(cuts[:-1],cuts[1:]))))
def q7():
    rows=[]
    for n in [100000,500000,1000000]:
        p,t=timed(lambda:prime_block((1,n+1)))
        for name,pool in [('sequential',None),('threads',ThreadPoolExecutor),('processes',ProcessPoolExecutor)]:
            if pool: z,u=timed(lambda:parallel(pool,n))
            else: z,u=p,t
            assert z==p
            rows.append(dict(n=n,method=name,count=len(z),seconds=u,speedup=t/u,efficiency=None if pool is None else t/u/2))
    d=pd.DataFrame(rows)
    for name,g in d.groupby('method'): plt.plot(g.n,g.seconds,'o-',label=name)
    plt.xlabel('Integers tested'); plt.ylabel('Seconds'); plt.legend(); savefig(7)
    return rows

# Q8
DATA=Path(os.environ.get('EXAM_DATA', str(ROOT/'data'/'transactions_1000000.csv')))
def generate_transactions(n=1000000):
    DATA.parent.mkdir(parents=True,exist_ok=True)
    if DATA.exists(): return
    rng=np.random.default_rng(808)
    types=np.array(['Deposit','Withdrawal','Transfer','Payment'])
    cities=np.array(['Accra','Kumasi','Tamale','Takoradi','Ho','Sunyani'])
    for start in range(0,n,100000):
        m=min(100000,n-start)
        df=pd.DataFrame(dict(transaction_id=np.arange(start+1,start+m+1),
          customer_id=rng.integers(1,50001,m),amount=np.round(rng.lognormal(5,1,m),2),
          date=(pd.Timestamp('2025-01-01')+pd.to_timedelta(rng.integers(0,365,m),unit='D')).strftime('%Y-%m-%d'),
          type=rng.choice(types,m),location=rng.choice(cities,m)))
        df.to_csv(DATA,index=False,header=start==0,mode='wt' if start==0 else 'at',compression='infer')
def frame_agg(df):
    s=df[(df.amount>=100)&(df.date>='2025-07-01')]
    s=s.assign(square=s.amount**2)
    return s.groupby(['type','location'],observed=True).agg(n=('amount','size'),total=('amount','sum'),sq=('square','sum'),minimum=('amount','min'),maximum=('amount','max')).reset_index()
def finish(rows):
    d=pd.DataFrame(rows,columns=['type','location','n','total','sq','minimum','maximum'])
    return d.groupby(['type','location'],observed=True).agg(n=('n','sum'),total=('total','sum'),sq=('sq','sum'),minimum=('minimum','min'),maximum=('maximum','max')).reset_index()
def process_data(method):
    if method=='pandas': return frame_agg(pd.read_csv(DATA))
    if method=='chunk':
        rows=[]
        for chunk in pd.read_csv(DATA,chunksize=50000):
            rows.extend(frame_agg(chunk).itertuples(index=False,name=None))
        return finish(rows)
    import gzip
    groups={}
    with open(DATA,'rt',newline='') as f:
        for r in csv.DictReader(f):
            a=float(r['amount'])
            if a<100 or r['date']<'2025-07-01': continue
            key=(r['type'],r['location'])
            if key not in groups: groups[key]=[0,0.,0.,math.inf,-math.inf]
            v=groups[key]; v[0]+=1; v[1]+=a; v[2]+=a*a; v[3]=min(v[3],a); v[4]=max(v[4],a)
    return pd.DataFrame([(*k,*v) for k,v in groups.items()],columns=['type','location','n','total','sq','minimum','maximum'])
def worker(method):
    import resource
    result,t=timed(lambda:process_data(method))
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb=peak/(1024**2 if sys.platform=='darwin' else 1024)
    print(json.dumps(dict(seconds=t,peak_mb=peak_mb,records=result.sort_values(['type','location']).to_dict('records'))))
def q8():
    generate_transactions()
    results={}
    for method in ['loop','pandas','chunk']:
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker',method],capture_output=True,text=True,check=True)
        results[method]=json.loads(p.stdout)
    ref=pd.DataFrame(results['pandas']['records']).set_index(['type','location']).sort_index()
    for v in results.values():
        test=pd.DataFrame(v['records']).set_index(['type','location']).sort_index()
        assert np.allclose(test.to_numpy(),ref.to_numpy(),rtol=1e-10)
    rows=[dict(method=k,seconds=v['seconds'],peak_mb=v['peak_mb']) for k,v in results.items()]
    fig,axs=plt.subplots(1,2,figsize=(8,3.8))
    for ax,col in zip(axs,['seconds','peak_mb']):
        ax.bar([r['method'] for r in rows],[r[col] for r in rows]); ax.set_ylabel(col)
    savefig(8)
    ref['mean']=ref.total/ref.n
    ref['sample_sd']=np.sqrt(np.maximum(0,(ref.sq-ref.total**2/ref.n)/(ref.n-1)))
    ref.to_csv(ROOT/'transaction_summary.csv')
    return dict(benchmarks=rows,rows=1000000,filtered=int(ref.n.sum()),file_mb=DATA.stat().st_size/1e6)

# Q9
NAMES='duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins logged_in num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate label difficulty'.split()
def q9():
    """Download public NSL-KDD files if missing. Official train/test split; tune only on training."""
    import urllib.request
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder,StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.model_selection import StratifiedKFold,GridSearchCV
    from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix
    NSL=ROOT/'data'/'nsl_kdd'
    NSL.mkdir(parents=True,exist_ok=True)
    for name in ['KDDTrain+.txt','KDDTest+.txt']:
        if not (NSL/name).exists():
            url='https://raw.githubusercontent.com/defcom17/NSL_KDD/master/'+name.replace('+','%2B')
            
            with urllib.request.urlopen(url,timeout=20) as response, open(NSL/(name+'.part'),'wb') as dest:
                import shutil
                shutil.copyfileobj(response,dest)
            (NSL/(name+'.part')).replace(NSL/name)
    train=pd.read_csv(NSL/'KDDTrain+.txt',names=NAMES)
    test=pd.read_csv(NSL/'KDDTest+.txt',names=NAMES)
    def features(d):
        x=d.drop(columns=['label','difficulty']).copy()
        x['log_bytes']=np.log1p(x.src_bytes+x.dst_bytes)
        return x
    X=features(train); Xt=features(test)
    y=(train.label!='normal').astype(int); yt=(test.label!='normal').astype(int)
    cat=['protocol_type','service','flag']; num=[c for c in X if c not in cat]
    prep=ColumnTransformer([('numeric',StandardScaler(),num),('categorical',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cat)])
    # Fixed stratified subset for feasible SVM training. Test remains complete.
    from sklearn.model_selection import train_test_split
    ids,_=train_test_split(np.arange(len(X)),train_size=min(8000,len(X)-1),stratify=y,random_state=39)
    cv=StratifiedKFold(3,shuffle=True,random_state=39)
    models=[('Logistic',LogisticRegression(max_iter=1500),{'logisticregression__C':[.1,1]}),
            ('Forest',RandomForestClassifier(n_estimators=100,random_state=39,n_jobs=1),{'randomforestclassifier__max_depth':[12,None]}),
            ('SVM',SVC(kernel='rbf'),{'svc__C':[.5,2]})]
    rows=[]
    for name,model,grid in models:
        pipe=make_pipeline(prep,model)
        search=GridSearchCV(pipe,grid,scoring='f1',cv=cv,n_jobs=1)
        _,t=timed(lambda:search.fit(X.iloc[ids],y.iloc[ids]))
        pred,u=timed(lambda:search.predict(Xt))
        best=search.best_estimator_
        score=best.decision_function(Xt) if hasattr(best,'decision_function') else best.predict_proba(Xt)[:,1]
        rows.append(dict(model=name,precision=precision_score(yt,pred),recall=recall_score(yt,pred),f1=f1_score(yt,pred),auc=roc_auc_score(yt,score),confusion=confusion_matrix(yt,pred).tolist(),training_seconds=t,inference_seconds=u,parameters=search.best_params_))
    pd.DataFrame(rows).drop(columns=['confusion','parameters']).set_index('model')[['precision','recall','f1','auc']].plot.bar(ylim=(0,1.05),figsize=(8,4))
    plt.ylabel('Score'); savefig(9)
    return dict(train_rows=len(train),test_rows=len(test),train_attack_fraction=float(y.mean()),test_attack_fraction=float(yt.mean()),training_subset=len(ids),models=rows)

# Q10
def ambient(t): return 25+5*np.sin(2*np.pi*t/24)
def rhs(t,y,k): return -k*(y-ambient(t))
def ode(h,k=.15,method='rk4'):
    t=np.linspace(0,48,round(48/h)+1); y=np.empty(len(t)); y[0]=40
    for i in range(len(t)-1):
        x=t[i]; v=y[i]; step=t[i+1]-x
        a=rhs(x,v,k)
        if method=='euler': y[i+1]=v+step*a
        else:
            b=rhs(x+step/2,v+step*a/2,k); c=rhs(x+step/2,v+step*b/2,k); d=rhs(x+step,v+step*c,k)
            y[i+1]=v+step*(a+2*b+2*c+d)/6
    return t,y
def q10():
    ref=integrate.solve_ivp(lambda t,y:rhs(t,y,.15),(0,48),[40],rtol=1e-12,atol=1e-13,dense_output=True)
    rows=[]
    for method in ['euler','rk4']:
        for h in [1.,.5,.1]:
            (t,y),sec=timed(lambda:ode(h,method=method))
            error=float(np.max(np.abs(y-ref.sol(t)[0])))
            rows.append(dict(method=method,step=h,max_error=error,seconds=sec,final=float(y[-1])))
    t,y=ode(.1); plt.plot(t,y,label='System, k=0.15'); plt.plot(t,ambient(t),'--',label='Ambient')
    for k in [.05,.30]:
        _,v=ode(.1,k); plt.plot(t,v,label=f'k={k}')
    plt.xlabel('Hours'); plt.ylabel('Temperature (C)'); plt.legend(); savefig(10)
    return dict(errors=rows,sensitivity=[dict(k=k,final=float(ode(.1,k)[1][-1])) for k in [.05,.15,.30]])
def main():
    out={}
    for i in range(1,11):
        print('Running',i,flush=True)
        try: out[str(i)]=globals()['q'+str(i)]()
        except Exception as e:
            if i!=9: raise
            out['9']={'unavailable':str(e)}
        (ROOT/'results.json').write_text(json.dumps(out,indent=2,default=lambda x:x.item()))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker': worker(sys.argv[2])
    else: main()
