"""teacher.py TEXTS.npz OUT.npz: what the published model says after every token of some texts: its 64 best next words and their shares. The weights come straight from the network, one layer after the
other, and both cards of a machine compute, each with half of the texts. LARGE: folder of large/ of the source. TEXTS: see texts.py"""
import concurrent.futures, copy, os, sys, time
from types import SimpleNamespace
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.environ['LARGE'], HERE + '/../../v390/swift']
import numpy as np, torch
import net, texts
import qwen4 as Q
from compress import pairs
from delta import Far
from far import Grams, Net_Files
P, B, BEST = Q.P, Q.B, 64; start = time.time(); log = lambda *a: print(f'{time.time() - start:6.0f} s ', *a, flush=True)


def shape(c, n):
    """What net.py wants to know about the model"""
    speed = c['rope_parameters']['rope_theta'] ** (-torch.arange(0, n.some, 2, dtype=torch.float64) / n.some)
    return SimpleNamespace(L=n.count, D=n.D, hidden=n.hidden, kv=n.G, H=n.H, HD=n.HD, E=n.E - 1, top=n.top, KH=n.KH, VH=n.VH, rank=c['hc_rank'] if 'hc_rank' in c else None, looks=[t != 'linear_attention' for t in c['layer_types']], skip=0., speed=speed, vocab=c['vocab_size'])


def plain(q, b=None): q = q.float().contiguous(); return q * 64, torch.full((q.shape[1],), 1 / 64), torch.zeros(q.shape[1]) if b is None else b


def layer(L, p, i, dev):
    """A layer of large/qwen4.py for net.py, and its experts on the card"""
    flat = lambda x: x.float().flatten(); g = {}
    for k, x in (('1', L.first), ('2', L.second)): g |= {'n' + k: x.n, 'z' + k: 0 * x.n, 'w' + k: x.n / B, 's' + k: torch.zeros(p.D)}
    wide = L.O.shape[0]; g['zo'] = torch.zeros(wide)
    if L.linear: g |= dict(ao=L.norm.float().expand(p.VH, net.UNIT).flatten(), conv=flat(L.conv[:, 0].T), rate=L.rate)
    else: g |= dict(ao=torch.ones(wide), nq=L.qn.repeat(p.kv), nk=L.kn.repeat(p.kv))
    if L.K is not None: g |= dict(pg=flat(L.pg), pc=flat((L.pc[:, 0] * L.pn.flatten()[:, None]).T))
    out = net.Layer(p, i, [L.K is not None and plain(L.K) or None, plain(L.first.down), plain(L.first.up), plain(L.A, L.shift), plain(L.O), plain(L.second.down), plain(L.second.up), plain(L.R)], g, dev)
    h, order = p.hidden, pairs(torch.arange(p.hidden, device=dev)); M, W = torch.empty(p.E + 1, p.D, 2 * h, dtype=net.half, device=dev), torch.empty(p.E + 1, h, p.D, dtype=net.half, device=dev); s1, s2 = torch.empty(p.E + 1, 2 * h, device=dev), torch.empty(p.E + 1, p.D, device=dev)
    for e in range(p.E + 1): q, f = net.tamed(L.M[e].to(dev)[order].T.float() * 64); M[e], s1[e] = q, f / 64; q, f = net.tamed(L.W[e].to(dev).T.float() * 64); W[e], s2[e] = q, f / 64
    return out, (s1, 0 * s1, s2, 0 * s2, torch.zeros(p.E + 1, h, device=dev), M, W)


def compare(files, L, p, i, h, e, T):
    """The same layer computed by large/qwen4.py, which made our file and was tested against the published code"""
    C = copy.copy(L); C.first, C.second = copy.copy(L.first), copy.copy(L.second); n = Q.Net(files.config, T); C.cuda(n); old = n.layer(C, h, e); del C
    l, x = layer(L, p, i, h.device); a, z, s, w = l.before(h, T, e); idx = net.route(p, s); share = net.shares(p, s, idx); new = a + net.Mixture.apply(z, share, *x, net.Plan(idx, share, p.E + 1))[:, None] * w[..., None]
    far = ((new - old).square().sum() / old.square().sum()).item(); log(f'layer {i}: {far:.1e} away from large/qwen4.py, the layer itself changes {((old - h).square().sum() / old.square().sum()).item():.3f}'); assert far < 1e-5


@torch.no_grad()
def main(source, out):
    files = Net_Files(Far(1)); c = files.config; n = Q.Net(c, 64); p = shape(c, n); t = texts.Texts(source); parts = t.batches(8192); N = sum(x.size for x, _ in parts); log(f'{len(t)} texts, {len(parts)} parts with {N} tokens')
    grams = Grams(files); at = [torch.from_numpy(grams.rows(x)) for x, _ in parts]; e = grams.fetch(torch.cat([a.view(-1, a.shape[-1]) for a in at])).flatten(1); log('n-grams', tuple(e.shape)); sizes = [x.size for x, _ in parts]; e = list(e.split(sizes))
    words = files(P + 'embed_tokens.weight', 'cpu'); H = [words[torch.from_numpy(x).long().flatten()][:, None].repeat(1, B, 1).bfloat16() for x, _ in parts]; cards = [torch.device('cuda', i) for i in range(torch.cuda.device_count())]; mine = [list(range(i, len(parts), len(cards))) for i in range(len(cards))]
    pool, crew = concurrent.futures.ThreadPoolExecutor(1), concurrent.futures.ThreadPoolExecutor(len(cards)); ahead = pool.submit(Q.Layer, files, n, 0); p.rank = None
    def work(card, L, i):
        with torch.no_grad(), torch.cuda.device(card):
            dev = cards[card]; l, x = layer(L, p, i, dev)
            for j in mine[card]:
                h, T = H[j].to(dev).float(), parts[j][0].shape[1]; g = e[j].to(dev).float() if L.K is not None else None; y = [l.before(h[a:a + 4096 // T * T or T], T, g[a:a + 4096 // T * T or T] if g is not None else None) for a in range(0, len(h), 4096 // T * T or T)]; h, z, s, w = (torch.cat(v) for v in zip(*y))
                idx = net.route(p, s); share = net.shares(p, s, idx); H[j].copy_((h + net.Mixture.apply(z, share, *x, net.Plan(idx, share, p.E + 1))[:, None] * w[..., None]).bfloat16())
    for i in range(p.L):
        L, ahead = ahead.result(), pool.submit(Q.Layer, files, n, i + 1) if i + 1 < p.L else None; p.rank = L.first.rank; T = parts[0][0].shape[1]
        if i in (0, 1, 3): compare(files, L, p, i, H[0][:T].to(cards[0]).float(), e[0][:T].to(cards[0]).float() if L.K is not None else None, T)
        list(crew.map(lambda k: work(k, L, i), range(len(cards))))
        if i % 4 == 0 or i + 1 == p.L: log(f'layer {i}: {np.mean([x.float().square().mean().item() for x in H[:4]])**.5:.4f}, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB')
        if L.K is not None: e = None
        del L
    g, head = Q.Gate(files, P + 'hyper_connection_mixer.', False), files('lm_head.weight', 'cpu'); best, shares, loss = {}, {}, {}
    def ends(card):
        with torch.no_grad(), torch.cuda.device(card):
            dev = cards[card]; end = net.End(plain(g.down), plain(g.up), g.n, 0 * g.n, g.n / B, dev); table = net.Words(head.T.float() * 64, np.full(len(head), 1 / 64, 'f4'), np.arange(len(head)), dev)
            for j in mine[card]:
                x, a, b, l = end(H[j].to(dev).float()), [], [], []; next_ = torch.from_numpy(np.roll(parts[j][0], -1, 1)).long().flatten().to(dev)
                for r, w in zip(x.split(512), next_.split(512)): y = table.score(r).log_softmax(-1); v, k = y.topk(BEST); a.append(k.int().cpu()); b.append(v.half().cpu()); l.append(y.gather(1, w[:, None])[:, 0].cpu())
                best[j], shares[j], loss[j] = (torch.cat(v).numpy() for v in (a, b, l))
    list(crew.map(ends, range(len(cards)))); t.store(out, parts, [best[j] for j in range(len(parts))], [shares[j] for j in range(len(parts))], [loss[j] for j in range(len(parts))]); log(out, f'{os.path.getsize(out) / 1e6:.0f} MB')


if __name__ == '__main__': main(*sys.argv[1:3])
