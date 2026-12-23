"""Share of the used files that an earlier session of the project had used: only these are needs.   writes data/known.json"""
import json
import numpy as np
R = {}
for o in ('local', 'cloud'):
    Z = np.load(f'data/exam_{o}.npz'); c = list(Z['session_columns']); S = Z['sessions']; R[o] = dict(used=int(S[:, c.index('used')].sum()), known=int(len(Z['needs'])))
    R[o]['share'] = R[o]['known'] / R[o]['used']
json.dump(R, open('data/known.json', 'w'), indent=1); print(R)
