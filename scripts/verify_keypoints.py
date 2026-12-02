"""Check every replay in <replays dir> against the keypoints in <keypoints dir>.

Usage: python scripts/verify_keypoints.py <replays dir> <keypoints dir>
"""
import gzip, json, os, re, sys
from multiprocessing import Pool
SRC, KP = sys.argv[1], sys.argv[2]
idx = json.load(open(os.path.join(KP, 'index.json')))
chunks = {}
def load_chunk(name):
    if name not in chunks:
        chunks[name] = {m['match']: m for m in json.load(gzip.open(os.path.join(KP, name)))['matches']}
    return chunks[name]
byno = {e['match']: e for e in idx['matches']}

def check(fname):
    errs = []
    d = json.load(gzip.open(os.path.join(SRC, fname)))
    e = byno.get(d['match'])
    if not e: return fname, ['missing from index']
    k = load_chunk(e['chunk'])[d['match']]
    if k['final_scores'] != d['final_scores']: errs.append('final_scores')
    if k['agents'] != d['agents']: errs.append('agents')
    if k['trained_matches'] != d.get('trained_matches', 0): errs.append('trained')
    if idx['arena'] != d['arena']: errs.append('arena')
    S = d['steps']; ks = list(range(0, S, 5)) + ([S-1] if (S-1) % 5 else [])
    if k['keysteps'] != ks: errs.append('keysteps')
    if len(k['shots']) != len(d['shots']): errs.append('nshots')
    for a, b in zip(k['shots'], d['shots']):
        if a[:4] != [b['step'], b['shooter'], b['target'], int(bool(b['tag']))] or any(abs(a[4+i]-b['end'][i]) > 0.006 for i in range(3)):
            errs.append('shot'); break
    f = d['frames']; bad = set()
    for j, s in enumerate(ks):
        for a in range(8):
            i = s*8+a; q = j*8+a
            if any(abs(k['pos_cm'][q*3+c] - f['pos'][i*3+c]*100) > 0.51 for c in range(3)): bad.add('pos')
            dy = (k['yaw_deg'][q] - f['yaw'][i]*57.29578) % 360
            if min(dy, 360-dy) > 0.51: bad.add('yaw')
            if k['down'][q] != f['down'][i]: bad.add('down')
            if k['crouch'][q] != f['crouch'][i]: bad.add('crouch')
            if f'{k["radio"][q]:04d}' != f['radio'][i]: bad.add('radio')
        if k['team_scores'][j*2:j*2+2] != f['team_scores'][s*2:s*2+2]: bad.add('team_scores')
    errs += sorted(bad)
    g = p = 0
    for s in d['shots']:
        if s['tag'] and s['target'] >= 0:
            if d['agents'][s['shooter']]['team'] == 'green': g += 5; p -= 3
            else: p += 5; g -= 3
    if (g, p) != (d['final_scores']['green'], d['final_scores']['pink']): errs.append('tag-derived score mismatch')
    return fname, errs

if __name__ == '__main__':
    files = sorted(n for n in os.listdir(SRC) if re.match(r'^match_\d+\.json\.gz$', n))
    with Pool(4) as p:
        res = p.map(check, files, chunksize=8)
    bad = [r for r in res if r[1]]
    print('checked', len(res), 'index entries', len(idx['matches']), 'problems', len(bad))
    for r in bad[:30]: print(r)
