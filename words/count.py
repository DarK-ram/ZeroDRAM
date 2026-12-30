"""count.py OUT LEAST SECONDS FILE...: the words of the column `text` of parquet files, see count.cpp"""
import ctypes, sys, threading, time
import pyarrow.parquet as pq
out, least, most = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
dll = ctypes.CDLL('./count.so'); dll.count.argtypes = ctypes.c_int, ctypes.c_void_p, ctypes.c_int64; dll.dump.argtypes = ctypes.c_char_p, ctypes.c_int64; dll.dump.restype = ctypes.c_int64
todo = [(f, i) for f in sys.argv[4:] for i in range(pq.ParquetFile(f).num_row_groups)]; whole = len(todo); lock, start, size = threading.Lock(), time.time(), [0] * 4
def work(k):
    while time.time() - start < most:
        with lock:
            if not todo: return
            f, i = todo.pop(0)
        for c in pq.ParquetFile(f).read_row_group(i, columns=['text'], use_threads=False).column('text').chunks:
            _, at, data = c.buffers(); wide = 8 if str(c.type).startswith('large') else 4
            o = memoryview(at).cast('B').cast('q' if wide == 8 else 'i'); a, b = o[c.offset], o[c.offset + len(c)]
            dll.count(k, data.address + a, b - a); size[k] += b - a
team = [threading.Thread(target=work, args=(k,)) for k in range(4)]; [t.start() for t in team]; [t.join() for t in team]
print(f'{whole - len(todo)} of {whole} groups, {sum(size) / 1e9:.1f} GB of text, {time.time() - start:.0f} s', flush=True)
print(dll.dump(out.encode(), least), 'words', f'{time.time() - start:.0f} s')
