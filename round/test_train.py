"""test_train.py: the whole way with a small random file: random texts, a teacher that is the same model with other scales, and a few steps"""
import ctypes, os, subprocess, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); os.environ |= dict(END='5', PAD='7'); import net, paper; net.half = net.real; from stage import Stage; import texts
rng = np.random.default_rng(0); sizes = [(int(a), int(b), int(c)) for a, b, c in zip(rng.integers(1, 40, 60), rng.integers(60, 300, 60), rng.integers(-1, 50, 60))]; ids = rng.integers(8, 1024, sum(a + b for a, b, _ in sizes)); at = 0
for a, b, c in sizes: ids[at + a + c] = 5 if c >= 0 else 9; at += a + b
np.savez('/tmp/x.npz', ids=ids.astype('i4'), sizes=np.array(sizes), kind=np.array(['think', 'web'] * 30), test=np.arange(60) % 10 < 2); t = texts.Texts('/tmp/x.npz'); p = paper.Paper(HERE + '/small.zdram', ctypes.CDLL(HERE + '/decode.so')); print('theta', p.theta); p.speed = torch.tensor(p.theta ** (-np.arange(0, 64, 2) / 64))
s = Stage(p, range(p.L), 'cpu', 0, True, True); parts = t.batches(1024); H, g = s.begin(parts[0][0]); s.forward(H, parts[0][0].shape[1], g, False); best, share, loss = [], [], []
with torch.no_grad():
    for k, v in s.knobs.items(): v += .1 * torch.as_tensor(np.random.default_rng(sum(map(ord, k))).normal(size=v.shape))
    for x, _ in parts: H, g = s.begin(x); H, _ = s.forward(H, x.shape[1], g, False); y = s.words.score(s.end(H)).log_softmax(-1); v, j = y.topk(64); best.append(j.numpy()), share.append(v.numpy()), loss.append(y.gather(1, torch.from_numpy(np.roll(x, -1, 1)).long().flatten()[:, None])[:, 0].numpy())
token = np.argsort(s.words.column.numpy()); t.store('/tmp/y.npz', parts, [token[b] for b in best], share, loss)
subprocess.run([sys.executable, '-W', 'ignore', HERE + '/train.py', HERE + '/small.zdram', '/tmp/x.npz', '/tmp/y.npz', '/tmp/out', 'minutes=1.2', 'look=.4', 'room=1024', 'thin=8', 'split=2', 'warm=5', 'speed=5', 'tests=3'], check=True)
for i in (0, 1): d = np.load(f'/tmp/out-{i}.npz'); print(i, len(d.files), d.files[:6], d.files[-3:])
