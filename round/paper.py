"""The file of Qwen4 for this engine, read with numpy alone: its vectors, and the integers of its matrices with the scales and biases of their columns. See docs/format.md and src/model.hpp"""
import ctypes, struct, numpy as np
HEAD, MORE, HYBRID, LAYER = '<8s12qq2f10q2f2i32s', '<4qq2f2qfI', '<q2Q12i', '<' + 'q2f' * 8 + 'q'
B, UNIT = 4, 128


class Paper:
    def __init__(self, path, decode, tight=None):
        """decode: decode.cpp as a library. tight: the library of the engine, which unpacks experts"""
        self.b = b = np.memmap(path, 'u1', 'r'); self.decode, self.tight = decode, tight; top = bytes(b[:4096]); at = 0
        def take(f):
            nonlocal at
            x = struct.unpack_from(f, top, at); at += struct.calcsize(f); return x
        h = take(HEAD); assert h[2] == 4, 'not a hybrid model'
        _, self.version, _, self.storage, self.L, self.D, self.hidden, self.kv, self.H, self.vocab, self.positions, self.bytes, self.small = h[:13]
        self.table, (_, self.place, self.norm, self.input, *_) = h[13:16], h[16:26]
        head, self.E, self.top, self.far, *first, self.seat, self.expert, self.skip, ways = take(MORE); self.first, self.HD = first, head
        self.layer, a, c, self.rank, self.KH, self.twins, self.asks, self.reach, self.grams, self.where, self.size, self.step, self.count, self.window, _ = take(HYBRID)
        # gram, book, prime, stop, factor[3]: seven numbers of 8 bytes, then the last gate
        self.gram, self.book, self.prime, self.stop, *self.factor = struct.unpack_from('<7q', top, at); at += 56
        self.last = [struct.unpack_from('<q2f', top, at + 16 * i) for i in range(2)]; self.front, = struct.unpack_from('<q', top, at + 32)
        self.looks, self.VH = [a >> i & 1 if i < 64 else c >> i - 64 & 1 for i in range(self.L)], self.KH * self.twins
        n = 128 + self.positions // 128; theta = np.rint(np.arctan2(*(float(self.read(a, n * 32, '<f4')[48]) for a in (h[21], h[20]))) ** -2); self.theta = theta  # the 17th of 32 speeds is theta ** -.5
        self.layers = [struct.unpack(LAYER, bytes(b[self.layer + i * struct.calcsize(LAYER):][:struct.calcsize(LAYER)])) for i in range(self.L)]
        self.entry = np.frombuffer(b[self.expert:self.expert + 16 * self.L * (self.E + 1)], [('at', '<i8'), ('bytes', '<u4'), ('check', '<u4')])

    def read(self, at, n, kind): return np.frombuffer(self.b[at:at + n * np.dtype(kind).itemsize], kind)

    def matrix(self, m, k, n, base=None):
        """The integers [k, n], the scales and the biases [n]: x -> x @ integers * scale + bias"""
        at, unit, lift = m; panels = n // 32; b = self.b if base is None else base; where = np.frombuffer(b[at:at + 4 * panels], '<u4').copy()
        q = np.empty((k, n), 'i2'); self.decode.weights(b.ctypes.data_as(ctypes.c_void_p), where.ctypes.data_as(ctypes.c_void_p), panels, k, q.ctypes.data_as(ctypes.c_void_p))
        side = np.stack([np.frombuffer(b[int(w) * 16 - 128:int(w) * 16], '<f2') for w in where]).astype('f4').reshape(panels, 2, 32)
        return q, side[:, 0].ravel() * np.float32(unit), side[:, 1].ravel() * np.float32(lift)

    def words(self, first=False):
        """The table of the tokens: integers [D, columns], the scale and the token of every column. first: that of the input"""
        at, unit, _ = self.first if first else self.table; panels = self.vocab // 32; where = self.read(at, panels, '<u4').copy()
        q = np.empty((self.D, self.vocab), 'i2'); self.decode.weights(self.b.ctypes.data_as(ctypes.c_void_p), where.ctypes.data_as(ctypes.c_void_p), panels, self.D, q.ctypes.data_as(ctypes.c_void_p))
        n = 4 if first or self.vocab > 65536 else 3  # small tables have tokens of 16 bits
        side = np.stack([np.frombuffer(self.b[int(w) * 16 - 64 * n:int(w) * 16], '<u2') for w in where]).reshape(panels, n, 32); token = side[:, 2].astype('i8')
        return q, side[:, 1].ravel().view('<f2').astype('f4') * np.float32(unit), (token | side[:, 3].astype('i8') << 16 if n == 4 else token).ravel()

    def shape(self, i):
        """Inputs and outputs of the eight matrices of a layer"""
        D, four, inner = self.D, B * self.D, -(-(self.rank + B) // 32) * 32; pad = lambda x: -(-x // 32) * 32
        wide = pad((2 * self.H + 2 * self.kv) * self.HD + (self.asks + 1) * UNIT) if self.looks[i] else (2 * self.KH + 2 * self.VH) * UNIT + 2 * pad(self.VH)
        out = self.H * self.HD if self.looks[i] else self.VH * UNIT
        return [(self.grams * self.size, 5 * D), (four, inner), (self.rank, four), (D, wide), (out, D), (four, inner), (self.rank, four), (D, pad(self.E + 1))]

    def dense(self, i, k):
        m = self.layers[i][3 * k:3 * k + 3]
        return self.matrix(m, *self.shape(i)[k]) if m[0] else None

    def vectors(self, i):
        D, four, o = self.D, B * self.D, self.shape(i)[4][0]; names = [(f'{k}{g}', D if k == 's' else four) for g in '12' for k in 'nzws'] + [('ao', o), ('zo', o)]
        names += [('nq', self.kv * self.HD), ('nk', self.kv * self.HD), ('iq', UNIT), ('ik', UNIT)] if self.looks[i] else [('conv', 4 * (2 * self.KH + self.VH) * UNIT), ('rate', self.VH)]
        if self.layers[i][0]: names += [('pg', four), ('pc', 4 * four)]
        x = self.read(self.layers[i][-1], sum(n for _, n in names), '<f2').astype('f4'); out = {}
        for k, n in names: out[k], x = x[:n], x[n:]
        return out

    def end(self):
        """The gate after the last layer: its two matrices, and n, z, w"""
        four, inner = B * self.D, -(-self.rank // 32) * 32; x = self.read(self.front, 2 * four, '<f2').astype('f4')
        return self.matrix(self.last[0], four, inner), self.matrix(self.last[1], self.rank, four), x[:four], x[four:], self.read(self.norm, four, '<f4').copy()

    def raw(self, i, e):
        """The bytes of an expert, unpacked. The last one of a layer is the one that all tokens use"""
        x = self.entry[i * (self.E + 1) + e]; p = int(x['at']); at, units = p & (1 << 43) - 16384, p >> 43 & 8191; b = np.array(self.b[at:at + int(x['bytes'])])
        if not units: return b
        o = np.empty(units * 16384, 'u1'); n = self.tight.zd_tight(ctypes.c_int64(self.D), ctypes.c_int64(self.hidden), 0, 0, b.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(len(b)), o.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(len(o)))
        assert n > 0, 'an expert is damaged'; return o[:n]

    def one(self, i, e):
        """(integers, scale, bias) of both matrices of an expert, and the mean of its hidden units. Columns of the first one: 16 gates, 16 factors, and so on"""
        b, h = self.raw(i, e), self.hidden; unit = np.frombuffer(b[:16], '<f4'); at = 16 + 2 * h
        return self.matrix((at, unit[0], unit[2]), self.D, 2 * h, b), self.matrix((at + 4 * (2 * h // 32), unit[1], unit[3]), h, self.D, b), np.frombuffer(b[16:16 + 2 * h], '<f2').astype('f4')

    def rows(self, ids):
        """ids [texts, tokens] -> what the table of n-grams has for them [texts, tokens, grams * size]"""
        ids = np.asarray(ids, 'i8'); stop = self.stop; f = [np.int64(x) for x in self.factor]; prime = self.read(self.prime, 2 * self.grams, '<i8').reshape(-1, 2)
        one = np.concatenate([np.full((len(ids), 1), stop), ids[:, :-1]], 1); two = np.concatenate([np.full((len(ids), 1), stop), one[:, :-1]], 1); two = np.where(one == stop, stop, two)
        with np.errstate(over='ignore'):
            mixed = ids * f[0] ^ one * f[1]; at = []
            for g in range(self.grams):
                if g == self.grams // 2: mixed = mixed ^ two * f[2]
                at.append((mixed.view('u8') % np.uint64(prime[g, 0])).astype('i8') + prime[g, 1])
        at = np.stack(at, -1); n = self.size // self.count * self.step // 8; each = (4096 - 4) // n
        flat, back = np.unique(at, return_inverse=True); place = self.gram + flat // each * 4096 + flat % each * n
        row = np.stack([self.b[p:p + n] for p in place.tolist()]); ring = np.concatenate([row, row[:, :4]], 1).astype('u4')
        i = np.arange(self.size // self.count) * self.step; w = ring[:, i // 8] | ring[:, i // 8 + 1] << 8 | ring[:, i // 8 + 2] << 16
        book = self.read(self.book, (1 << self.window) * self.count, '<f4').reshape(-1, self.count)
        return book[w >> (i % 8).astype('u4') & (1 << self.window) - 1].reshape(len(flat), -1)[back.reshape(at.shape)].reshape(*ids.shape, -1)
