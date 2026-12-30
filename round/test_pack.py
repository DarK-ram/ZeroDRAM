"""test_pack.py MODEL.zdram: the experts of two layers unpacked by a card against those unpacked by the processor, and how long products take"""
import ctypes, os, sys, time, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import net, paper
from pack import Pack
p = paper.Paper(sys.argv[1], ctypes.CDLL(HERE + '/decode.so')); t = time.time(); k = Pack(p, [0, 21], 'cuda:0'); print(f'{time.time() - t:.1f} s for two layers, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB'); bad = 0; rng = np.random.default_rng(0)
for i in (0, 21):
    k.open(i); j = k.layers.index(i)
    for e in (*rng.integers(0, 256, 6), 256):
        a, b, mean = p.one(i, e); f = k.factor[j, e].cpu()
        for x, y, g in ((k.M[e], a, f[:2 * p.hidden]), (k.W[e], b, f[2 * p.hidden:])): bad += not torch.equal(x.cpu(), (torch.from_numpy(y[0].astype('f4')) * g).half())
    print(i, 'largest length of a column', float(k.length[j].max()), 'columns divided', float((k.factor[j] < 1).float().mean()), 'different', bad)
torch.cuda.synchronize(); t = time.time()
for _ in range(5): k.now = None; k.open(0); k.now = None; k.open(21)
torch.cuda.synchronize(); print(f'{(time.time() - t) * 100:.1f} ms to unpack a layer')
for n in (16, 64, 256, 2048):
    x = torch.randn(n, 2048, device='cuda').half() / 8; torch.cuda.synchronize(); t = time.time()
    for r in range(200): y = x @ k.M[r]
    torch.cuda.synchronize(); d = time.time() - t; print(f'{n} rows: {200 * n * 2048 * 1024 * 2 / d / 1e12:.1f} T operations a second, {d / 200 * 1e6:.0f} us each')
assert not bad
