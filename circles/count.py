"""count.py OUT.csv FILE...: how often does the original Qwen4-35B-A3B go round in circles? Its own answers from shisuiki/Qwen4-35B-A3B-Traces (Apache-2.0), judged by the rule of the engine"""
import collections, csv, ctypes, os, sys, numpy as np, pyarrow.parquet as pq
END = 248069; lib = ctypes.CDLL(os.path.abspath('circles/ring.so')); out = csv.writer(open(sys.argv[1], 'w')); table = collections.defaultdict(lambda: [0] * 6)
out.writerow('source mode effort temperature shard finish prompt thoughts answer ended round round_answer'.split())
def rings(t, a, b, least, share):
    o = np.empty(len(a), 'i4'); lib.rings(t.ctypes.data_as(ctypes.c_void_p), a.ctypes.data_as(ctypes.c_void_p), b.ctypes.data_as(ctypes.c_void_p), ctypes.c_long(len(a)), least, share, o.ctypes.data_as(ctypes.c_void_p)); return o
for path in sys.argv[2:]:
    f = pq.ParquetFile(path); cols = ['source', 'mode', 'reasoning_effort', 'temperature', 'shard_id', 'finish_reason', 'prompt_len', 'response_token_ids']
    for g in f.iter_batches(4096, columns=cols):
        x = g.column('response_token_ids'); at = x.offsets.to_numpy().astype('i8'); t = x.values.to_numpy().astype('i4'); a, b = at[:-1].copy(), at[1:].copy()
        d = {c: g.column(c).to_pylist() for c in cols[:-1]}; think = np.array([m == 'chat_think' for m in d['mode']])
        ends = np.flatnonzero(t == END); i = np.searchsorted(ends, a); stop = np.where(i < len(ends), ends[np.minimum(i, len(ends) - 1)] if len(ends) else 1 << 60, 1 << 60); has = think & (stop < b)
        cut = np.where(think, np.where(has, stop, b), a)  # where the thoughts end
        one, two = rings(t, a, cut, 200, 3), rings(t, np.where(has, cut + 1, cut), b, 400, 8)
        for r in range(len(a)):
            temp = round(d['temperature'][r], 2); v = 'BF16' if d['shard_id'][r] < 200 else 'later'
            out.writerow([d['source'][r], d['mode'][r], d['reasoning_effort'][r], temp, d['shard_id'][r], d['finish_reason'][r], d['prompt_len'][r], cut[r] - a[r], b[r] - cut[r], int(has[r]), one[r], two[r]])
            n = table[d['mode'][r], d['reasoning_effort'][r], temp, v]; n[0] += 1; n[1] += int(cut[r] - a[r]); n[2] += int(one[r] >= 0); n[3] += int(think[r] and not has[r]); n[4] += int(two[r] >= 0); n[5] += int(b[r] - cut[r])
    print(path, flush=True)
print(f"{'mode':15} {'effort':7} {'T':>4} {'from':6} {'answers':>8} {'mean of thoughts':>17} {'circles in them':>16} {'not ended':>10} {'mean of answers':>16} {'circles there':>14}")
for k, n in sorted(table.items(), key=str): print(f"{k[0]:15} {str(k[1]):7} {k[2]:4} {k[3]:6} {n[0]:8d} {n[1] / n[0]:17.0f} {100 * n[2] / n[0]:15.2f}% {100 * n[3] / n[0]:9.2f}% {n[5] / n[0]:16.0f} {100 * n[4] / n[0]:13.2f}%")
