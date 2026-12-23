"""The fresh stretch al_e with the sealed programs: only the folder of the raw files differs.
Usage: memory_e.py first | places        writes raw/first_al_e.pkl, data/exam_e.npz"""
import io, json, sys
sys.path.insert(0, 'code')
RAW = 'raw/al_e/raw/'
if sys.argv[1] == 'first':
    t = open('code/first_al.py').read(); assert t.count('../need/raw/') == 3; sys.argv = ['first_al.py', 'al_e']; exec(compile(t.replace('../need/raw/', RAW), 'code/first_al.py', 'exec'))
else:
    import numpy as np, memory
    memory.RAW = RAW; memory.run('file', 'exam_e', ['al_e'], np.array(json.load(open('data/weights.json'))['file']['w']))
