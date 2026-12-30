"""The experts of some layers as they are in the file, 3 bits a weight, on a card, and unpacked to half precision one layer after the other"""
import ctypes
import os
import numpy as np
import torch
import net
HERE = os.path.dirname(os.path.abspath(__file__))
BITS = np.array([2, 3, 4, 5, 6, 7, 8, 2, 3, 4, 5, 6, 7, 9, 11, 13])


def sections(b, at, inputs):
    """Where the sections of 1,024 inputs of the panels at these places begin [panels, inputs / 1024], counted from the start of b"""
    out = np.empty((len(at), -(-inputs // 1024)), 'i8'); p = np.array(at, 'i8')
    for k in range(out.shape[1]):
        out[:, k] = p; count = b[p[:, None] + np.arange(32)].reshape(-1, 16, 2).astype('i8') @ np.array([1, 256]); p = p + 32 + (count.sum(1) + 15) // 16 * 16 + count @ (16 * (BITS - 1))
    return out


class Pack:
    """layers: their numbers. The matrices of the layer that is open are M [experts, D, 2h] and W [experts, h, D], see net.Mixture"""
    def __init__(self, p, layers, dev, room=None):
        """room: a Pack whose memory for the open layer is used, too"""
        self.p, self.layers, self.dev, self.E = p, list(layers), torch.device(dev), p.E + 1; D, h, n = p.D, p.hidden, self.E; self.cuda = self.dev.type == 'cuda'; side, parts, self.table, at = {k: [] for k in ('s1', 'b1', 's2', 'b2', 'mean')}, [], [], 0
        for i in self.layers:
            rows = []
            for e in range(n):
                b = p.raw(i, e); u = np.frombuffer(b[:16], '<f4'); where = np.frombuffer(b[16 + 2 * h:16 + 2 * h + 4 * ((2 * h + D) // 32)], '<u4').astype('i8') * 16; a, c = where[:2 * h // 32], where[2 * h // 32:]
                x = b[where[:, None] - 128 + np.arange(128)].view('<f2').reshape(-1, 2, 32).astype('f4'); k = len(a); side['s1'].append(x[:k, 0].ravel() * u[0]), side['b1'].append(x[:k, 1].ravel() * u[2]), side['s2'].append(x[k:, 0].ravel() * u[1]), side['b2'].append(x[k:, 1].ravel() * u[3])
                side['mean'].append(np.frombuffer(b[16:16 + 2 * h], '<f2').astype('f4')); q = np.zeros(-(-len(b) // 256) * 256, 'u1'); q[:len(b)] = b; parts.append(torch.from_numpy(q)); rows.append((sections(b, a, D) + at, sections(b, c, h) + at)); at += len(q)
            self.table.append(rows)
        self.data = torch.cat(parts).to(self.dev); del parts; self.side = {k: torch.from_numpy(np.stack(v).reshape(len(self.layers), n, -1)).to(self.dev).to(net.real) for k, v in side.items()}
        self.M, self.W = (room.M, room.W) if room else (torch.empty((n, *s), device=self.dev, dtype=net.half) for s in ((D, 2 * h), (h, D)))
        if self.cuda:
            self.lib = ctypes.CDLL(os.environ.get('UNFOLD', HERE + '/unfold.so')); assert self.lib.section_size() == 24
            kind = np.dtype([('at', '<i8'), ('out', '<i8'), ('wide', '<i4'), ('factor', '<i4')])
            def list_of(rows):
                """Every section: where it is, where its numbers go to (M, then W), how many columns there are, and its first factor"""
                t = []
                for e, (a, c) in enumerate(rows):
                    for x, begin, wide, f in ((a, e * D * 2 * h, 2 * h, 0), (c, n * D * 2 * h + e * h * D, D, 2 * h)):
                        y = np.zeros(x.shape, kind); col = np.arange(len(x))[:, None] * 32; y['at'], y['out'], y['wide'], y['factor'] = x, begin + np.arange(x.shape[1])[None] * 1024 * wide + col, wide, e * (2 * h + D) + f + col; t.append(y.ravel())
                return torch.from_numpy(np.concatenate(t).view('u1').copy()).to(self.dev)
            self.lists = [list_of(r) for r in self.table]
            if room: self.both = room.both
            else: self.both = torch.empty(self.M.numel() + self.W.numel(), device=self.dev, dtype=net.half); self.M, self.W = self.both[:self.M.numel()].view(self.M.shape), self.both[self.M.numel():].view(self.W.shape)
        self.factor = torch.ones(len(self.layers), n, 2 * h + D, device=self.dev, dtype=torch.float32); self.length = torch.empty_like(self.factor); self.now = None
        for k, i in enumerate(self.layers):  # columns longer than 128 are divided by a power of two
            self.open(i); f = torch.stack([torch.cat([q[e].to(torch.float32).square().sum(0) for q in (self.M, self.W)]) for e in range(n)]).sqrt(); self.factor[k] = torch.exp2(-torch.ceil(torch.log2(f.clamp(min=1) / 128)).clamp(min=0)); self.length[k] = f * self.factor[k]
        self.now = None; a = 2 * h; self.side['s1'] /= self.factor[:, :, :a]; self.side['s2'] /= self.factor[:, :, a:]

    def open(self, i):
        """Unpacks the experts of a layer"""
        if self.now == i: return
        k = self.layers.index(i); self.now = i; h2 = 2 * self.p.hidden
        if self.cuda:
            t = self.lists[k]; self.both.zero_(); ptr = lambda x: ctypes.c_void_p(x.data_ptr())
            bad = self.lib.unfold(self.dev.index or 0, ptr(self.data), ptr(t), len(t) // 24, ptr(self.both), ptr(self.factor[k]), ctypes.c_void_p(torch.cuda.current_stream(self.dev).cuda_stream)); assert not bad, f'the card says {bad}'
        else:
            for e in range(self.E):
                (q, _, _), (r, _, _), _ = self.p.one(i, e); f = self.factor[k, e]; self.M[e], self.W[e] = torch.as_tensor(q).to(net.half) * f[:h2].to(net.half), torch.as_tensor(r).to(net.half) * f[h2:].to(net.half)

    def sides(self, i): k = self.layers.index(i); return {n: x[k] for n, x in self.side.items()}
