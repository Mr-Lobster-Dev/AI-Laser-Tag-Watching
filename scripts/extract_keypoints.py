"""Extract compact keypoints from laser tag replays.

Usage: python scripts/extract_keypoints.py <replays dir> <out dir> [limit]
Writes keypoints_<from>-<to>.json.gz (one per 10,000 matches) and index.json. See docs/KEYPOINTS_FORMAT.md.
"""
import gzip, json, sys, os, re
from multiprocessing import Pool
STRIDE = 5  # every 5 sim steps = 2 per second
N = 8

def kp(path):
    d = json.load(gzip.open(path))
    S = d['steps']; f = d['frames']
    idx = list(range(0, S, STRIDE))
    if idx[-1] != S - 1: idx.append(S - 1)
    pos, yaw, down, crouch, radio, scores = [], [], [], [], [], []
    for s in idx:
        b = s * N
        for a in range(N):
            p = f['pos'][(b + a) * 3:(b + a) * 3 + 3]
            pos += [round(p[0] * 100), round(p[1] * 100), round(p[2] * 100)]
            yaw.append(round(f['yaw'][b + a] * 57.29578) % 360)
            down.append(int(f['down'][b + a])); crouch.append(int(f['crouch'][b + a]))
            radio.append(int(f['radio'][b + a]))
        scores += [f['team_scores'][s * 2], f['team_scores'][s * 2 + 1]]
    shots = [[s['step'], s['shooter'], s['target'], int(bool(s['tag'])),
              round(s['end'][0], 2), round(s['end'][1], 2), round(s['end'][2], 2)] for s in d['shots']]
    fs = d['final_scores']
    return {
        'match': d['match'], 'trained_matches': d.get('trained_matches', 0),
        'aim_rewards': bool(d.get('aim_rewards', False)), 'duel_hints': bool(d.get('duel_hints', False)),
        'steps': S, 'dt': d['dt'], 'agents': d['agents'],
        'final_scores': fs,
        'n_shots': len(d['shots']), 'n_tags': sum(1 for s in d['shots'] if s['tag']),
        'keysteps': idx, 'pos_cm': pos, 'yaw_deg': yaw, 'down': down, 'crouch': crouch,
        'radio': radio, 'team_scores': scores,
        'shots': shots,
        'shots_fields': ['step', 'shooter', 'target', 'tag', 'end_x', 'end_y', 'end_z'],
    }

def one(path):
    try:
        return kp(path)
    except Exception as e:
        return {'error': str(e), 'path': path}

if __name__ == '__main__':
    src, out = sys.argv[1], sys.argv[2]
    files = sorted(os.path.join(src, n) for n in os.listdir(src) if re.match(r'^match_\d+\.json\.gz$', n))
    if len(sys.argv) > 3: files = files[:int(sys.argv[3])]
    with Pool(4) as p:
        res = p.map(one, files, chunksize=4)
    errs = [r for r in res if 'error' in r]
    print('errors', errs)
    res = [r for r in res if 'error' not in r]
    arena = json.load(gzip.open(files[0]))['arena']
    os.makedirs(out, exist_ok=True)
    chunks = {}
    for r in res: chunks.setdefault(r['match'] // 10000, []).append(r)
    index = []
    for c, ms in sorted(chunks.items()):
        name = f'keypoints_{c*10000:06d}-{c*10000+9999:06d}.json.gz'
        doc = {'format': 'laser-tag-keypoints', 'version': 1, 'step_stride': STRIDE,
               'notes': 'pos_cm/yaw_deg/down/crouch/radio are flat [keystep*8+agent] (pos x3). team_scores flat [keystep*2]. shots rows follow shots_fields; end in metres.',
               'matches': ms}
        with gzip.open(os.path.join(out, name), 'wt', compresslevel=9) as fh:
            json.dump(doc, fh, separators=(',', ':'))
        for m in ms:
            fs = m['final_scores']
            index.append({'match': m['match'], 'chunk': name, 'green': fs['green'], 'pink': fs['pink'],
                          'winner': fs['winner'], 'tags': m['n_tags'], 'shots': m['n_shots'],
                          'trained_matches': m['trained_matches']})
    json.dump({'step_stride': STRIDE, 'count': len(index), 'arena': arena, 'matches': index},
              open(os.path.join(out, 'index.json'), 'w'), separators=(',', ':'))
    print('matches', len(index), 'chunks', len(chunks))
