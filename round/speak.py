"""speak.py PROGRAM MODEL ASKS.jsonl OUT.jsonl SHARE/SHARES MINUTES [MORE...]: lets a model answer requests with long thoughts, four at a time, and keeps what it writes.

How often does it go round in circles? The same requests in several ways: as the app asks (temperature .6), as Qwen advises (1.0 and the 20 best) and without chance.
Behind MINUTES: more arguments for the server. The environment: WAYS (their names), ANSWER (tokens of an answer after which it is cut)."""
import http.client, json, os, subprocess, sys, threading, time
program, model, asks, out, share, minutes, *more = sys.argv[1:]; share, shares = map(int, share.split('/')); PORT = 47700
WAYS = {'app': dict(temperature=.6, top_p=.95, top_k=40, seed=1), 'again': dict(temperature=.6, top_p=.95, top_k=40, seed=2), 'maker': dict(temperature=1., top_p=.95, top_k=20, seed=3), 'best': dict(temperature=0)}
ways = os.environ.get('WAYS', 'app,maker,best,again').split(','); most = int(os.environ.get('ANSWER', 1200)); end = time.time() + 60 * float(minutes)
rows = [json.loads(l) for l in open(asks, encoding='utf-8')]
todo = [(i, w) for w in ways for i in range(len(rows))]; todo = todo[share::shares]; done = 0
life = subprocess.Popen([program, 'serve', model, '--port', str(PORT), '--tied', '--power', 'full', *more], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=open(out + '.log', 'w'))
for _ in range(600):
    try:
        c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=5); c.request('GET', '/health')
        if c.getresponse().status == 200: break
    except OSError: pass
    if life.poll() is not None: sys.exit('the program has ended: ' + open(out + '.log').read()[-500:])
    time.sleep(1)
lock, begun, total = threading.Lock(), time.time(), [0]
def one(i, way):
    r = rows[i]; body = dict(messages=r['messages'], stream=True, stream_options=dict(include_usage=True), max_tokens=12000, user=f'{i}-{way}', **r['body'], **WAYS[way])
    c = http.client.HTTPConnection('127.0.0.1', PORT, timeout=900); c.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'}); a = c.getresponse()
    thoughts, answer, how, last, pieces = [], [], '', {}, [0, 0]
    for line in a:
        if not line.startswith(b'data: {'): continue
        j = json.loads(line[6:]); last.update({k: j[k] for k in ('usage', 'zerodram') if j.get(k)})
        for x in j.get('choices') or []:
            d = x.get('delta') or {}; how = x.get('finish_reason') or how
            if d.get('reasoning_content'): thoughts.append(d['reasoning_content']); pieces[0] += 1
            if d.get('content'): answer.append(d['content']); pieces[1] += 1
        total[0] += 1
        if pieces[1] >= most: how = 'cut'; break
        if time.time() > end + 240: how = 'late'; break
    c.close()
    return dict(ask=i, kind=r['kind'], test=r['test'], site=r['site'], code=r['code'], way=way, how=how, thoughts=''.join(thoughts), answer=''.join(answer), pieces=pieces, **last)
def work(f):
    global done
    while time.time() < end:
        with lock:
            if not todo: return
            i, way = todo.pop(0)
        t = time.time()
        try: r = one(i, way)
        except Exception as e: r = dict(ask=i, way=way, how='failed: ' + repr(e)[:200])
        r['seconds'] = round(time.time() - t, 1)
        with lock:
            f.write(json.dumps(r, ensure_ascii=False) + '\n'); f.flush(); done += 1; s = time.time() - begun
            print(f"{s:5.0f} s, {total[0] / s:4.1f} pieces a second | {r.get('kind')} {i} {way}: {r['how']} {r.get('pieces')} | {r.get('thoughts', '')[-90:]!r}", flush=True)
with open(out, 'w', encoding='utf-8') as f:
    team = [threading.Thread(target=work, args=(f,)) for _ in range(int(os.environ.get('AT_ONCE', 4)))]; [t.start() for t in team]; [t.join() for t in team]
print(f'{done} answers, {len(todo)} left, {total[0]} pieces in {time.time() - begun:.0f} s'); life.stdin.close()
try: life.wait(30)
except subprocess.TimeoutExpired: life.kill()
