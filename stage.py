import sys, re, pickle, cloudpickle, os, time, types
a, b = int(sys.argv[1]), int(sys.argv[2])
src = open('run_all.py').read()
parts = re.split(r'\n# ===== CELL (\d+) =====\n', src)
header = parts[0]
cells = {int(parts[i]): parts[i+1] for i in range(1, len(parts), 2)}
g = {'__name__': '__main__'}
exec(header, g); exec("import seaborn as sns, time, os, json, re, math, warnings, joblib, sklearn\nimport numpy as np, pandas as pd\nimport matplotlib.pyplot as plt", g)
if os.path.exists('state.pkl'):
    st = cloudpickle.load(open('state.pkl','rb')); g.update(st)
t0=time.time()
for k in sorted(cells):
    if a <= k <= b:
        exec(compile(cells[k], f'cell{k}', 'exec'), g)
skip = {'__builtins__','display','plt','sns'}
st = {}
for k, v in g.items():
    if k in skip or k.startswith('__') or isinstance(v, types.ModuleType): continue
    try: cloudpickle.dumps(v); st[k] = v
    except Exception: pass
cloudpickle.dump(st, open('state.pkl','wb'))
print(f'--- stage {a}-{b} done in {time.time()-t0:.0f}s, state vars: {len(st)}')
