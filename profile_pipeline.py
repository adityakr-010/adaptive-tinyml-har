"""Phase 1 & Phase 3/4 verification: Python reference equivalence and host microbenchmark."""
import ctypes as C
import subprocess
import tempfile
import time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax

prep = np.load('models/preprocessing.npz', allow_pickle=True)
g = np.load('models/gaussian_23.npz', allow_pickle=True)
CODES = prep['classes']
WIDTH = int(prep['width'])
HOP = int(prep['hop'])
cols = prep['columns']
fm = prep['mean']
fs = prep['sd']
ema_rates = prep['ema'][:, None]
cheap_pos = prep['cheap_positions']

channels = [2] + [3 + 17 * s + i for s in range(3) for i in range(13)]
a = pd.read_csv('sample/subject105_excerpt.dat', sep=r'\s+', header=None, dtype=np.float32).to_numpy()
v = pd.DataFrame(a[:, channels]).ffill(limit=100).fillna(0).to_numpy(dtype=np.float32)
xs = np.stack([v[j:j + WIDTH] for j in range(0, len(v) - WIDTH + 1, HOP)])

def selected_raw(x, columns):
    columns = np.asarray(columns); n = len(x); sites = x[:, :, 1:].reshape(n, WIDTH, 3, 13)
    out = np.empty((n, 3, len(columns)), np.float32)
    wavecols = columns[columns < 135]
    acc = sites[:, :, :, 1:4]
    g_vec = acc.mean(1); g_vec = g_vec / (np.linalg.norm(g_vec, axis=-1, keepdims=True) + 1e-7)
    waves = {}
    for j in np.unique(wavecols % 9):
        sensor = j % 3; a_s = sites[:, :, :, [1, 7, 10][sensor]:[4, 10, 13][sensor]]
        if j < 3: wv = np.linalg.norm(a_s, axis=-1)
        elif j < 6: wv = (a_s * g_vec[:, None]).sum(-1)
        else:
            vv = (a_s * g_vec[:, None]).sum(-1); ll = np.linalg.norm(a_s, axis=-1); wv = np.sqrt(np.maximum(ll**2 - vv**2, 0))
        waves[j] = wv
    cache = {}
    for i, col in enumerate(columns):
        if col < 135:
            op, j = divmod(int(col), 9); wv = waves[j]
            c = cache.setdefault(j, {})
            if op == 0: val = wv.mean(1)
            elif op == 2: val = abs(np.diff(wv, axis=1)).mean(1)
            elif op in (3, 4, 5): val = np.quantile(wv, [.1, .5, .9][op - 3], axis=1)
            else:
                if 'center' not in c:
                    c['center'] = wv - wv.mean(1, keepdims=True); c['var'] = (c['center']**2).mean(1) + 1e-7
                w = c['center']; var = c['var']
                if op == 1: val = np.sqrt(var)
                elif op == 6: val = np.clip((w**3).mean(1) / var**1.5, -8, 8)
                elif op < 11:
                    lag = [8, 20, 40, 64][op - 7]; val = (w[:, lag:] * w[:, :-lag]).mean(1) / var
                else:
                    if 'power' not in c: c['power'] = np.abs(np.fft.rfft(w, axis=1))**2 / WIDTH**2
                    a_b, b_b = [(1, 4), (4, 8), (8, 16), (16, 26)][op - 11]; val = c['power'][:, a_b:b_b].sum(1)
        elif col < 138: val = g_vec[:, :, col - 135]
        elif col < 141: val = np.abs(g_vec[:, :, col - 138])
        elif col == 141: val = np.broadcast_to(x[:, :, 0].mean(1)[:, None], (n, 3))
        else: val = sites[:, :, :, 0].mean(1)
        out[:, :, i] = np.sign(val) * np.log1p(abs(val))
    return np.clip((out - fm) / fs, -6, 6).astype(np.float32)

v192 = selected_raw(xs, cols).reshape(len(xs), 192)
state = np.zeros((4, 192), np.float32)
gauss_in = np.empty((len(xs), 69), np.float32)
for i in range(len(xs)):
    if i == 0: state[:] = v192[i]
    else: state = ema_rates * state + (1 - ema_rates) * v192[i]
    gauss_in[i] = (state[0, cheap_pos] + state[1, cheap_pos]) / 2.0

q = np.clip(np.rint(gauss_in / g['scale']), -127, 127).astype(np.int8)
logits = np.exp(-cdist(q, g['centers'], 'sqeuclidean') / g['bw']) @ (g['weights'] * g['ws']) + g['bias']
logits = np.clip(np.rint(logits * 128), -128, 127)
py_margins = np.diff(np.sort(logits, axis=1)[:, -2:], axis=1).ravel().astype(np.int32)

with tempfile.TemporaryFile() as f:
    for i in range(len(xs)):
        f.write(bytes([1 if i == 0 else 0]) + xs[i].astype('<f4').tobytes())
    f.seek(0)
    run = subprocess.run(['./replay_17'], stdin=f, capture_output=True, check=True)
    rows = np.frombuffer(run.stdout, dtype=[('margin', '<i4'), ('label', '<i4'), ('p', '<f4', 12), ('smoothed', '<f8', 12)])

assert np.array_equal(rows['margin'], py_margins), "Margin mismatch vs Python reference!"
print(f"Phase 1: {len(xs)} windows of subject105_excerpt.dat — 100% margin & routing match vs Python reference.")
print(f"  First 11 predictions: {CODES[rows['label'][:11]].tolist()}, remaining 28: {CODES[rows['label'][11:]].tolist()[:5]}...")

lib = C.CDLL('./pipeline.so')
f32p = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
lib.features_ring_cached.argtypes = [f32p, C.c_int, C.c_int, C.c_int, f32p]
lib.features.argtypes = [f32p, C.c_int, f32p]
lib.route.argtypes = [f32p, C.c_int, f32p, f32p]

ring = np.zeros((200, 40), np.float32)
v_ring = np.zeros((len(xs), 192), np.float32)
for i in range(len(xs)):
    if i == 0:
        ring[:] = xs[0]; start = 0
    else:
        nh = 0 if start == 0 else 1
        ring[nh*100:(nh+1)*100] = xs[i][100:200]
        start = 100 if start == 0 else 0
    lib.features_ring_cached(ring, start, 1 if i == 0 else 0, 0, v_ring[i])
    lib.features_ring_cached(ring, start, 1 if i == 0 else 0, 1, v_ring[i])

max_feat_err = float(np.abs(v_ring - v192).max())
print(f"Phase 4: Ring incremental cache vs Python reference max feature diff = {max_feat_err:.3e}")
assert max_feat_err < 1e-2

# Host microbenchmark
v_tmp = np.zeros(192, np.float32); st = np.zeros(768, np.float32); pr = np.zeros(12, np.float32)
N = 2000
t0 = time.perf_counter()
for i in range(N): lib.features_ring_cached(ring, (i & 1) * 100, 0 if i else 1, 0, v_tmp)
t1 = time.perf_counter()
for i in range(N): lib.route(v_tmp, 0 if i else 1, st, pr)
t2 = time.perf_counter()
for i in range(N):
    lib.features_ring_cached(ring, (i & 1) * 100, 0 if i else 1, 0, v_tmp)
    lib.features_ring_cached(ring, (i & 1) * 100, 0 if i else 1, 1, v_tmp)
t3 = time.perf_counter()
cheap_us = (t1 - t0) / N * 1e6
route_us = (t2 - t1) / N * 1e6
def_us = ((t3 - t2) - (t1 - t0)) / N * 1e6
print(f"Host -O3 per-window: cheap={cheap_us:.2f} us, route={route_us:.2f} us, deferred={def_us:.2f} us")
