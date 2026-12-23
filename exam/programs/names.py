"""How many tokens does a headline have that is only the name of the file?   writes data/names.json"""
import glob, json, sys
import numpy as np
from tokenizers import Tokenizer
T = Tokenizer.from_file(sys.argv[1]); R = {}
for s in ('tm-pi-extensions', 'pi-web', 'tm-pi-for-excel', 'tm-pine-of-glass', 'tm-pinet', 'al_b', 'al_c', 'al_d'):
    names = json.load(open(f'../need/raw/names_{s}.json')); names = names.values() if isinstance(names, dict) else names; x = [n[2] for n in names if n[1] == 0 or n[1] == 'file']; x = x[::max(1, len(x) // 4000)]
    n = np.array([len(e.ids) + 1 for e in T.encode_batch([str(a) for a in x])]); R[s] = dict(names=len(x), mean=float(n.mean()), median=float(np.median(n)), p90=float(np.quantile(n, .9))); print(s, R[s])
json.dump(R, open('data/names.json', 'w'), indent=1)
