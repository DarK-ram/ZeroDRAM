"""compose.py TREE ASKS.txt OUT.jsonl: the messages that the page of the app makes of these requests, for deep thoughts. A third of them with the button for programs on"""
import json, os, sys
tree, asks, out = sys.argv[1:4]; sys.path[:0] = [tree + '/tests', tree + '/python']; os.chdir(tree + '/tests')
import test_page
rows, seen = [], {}
for l in open(asks, encoding='utf-8'):
    if l.startswith('#') or not l.strip(): continue
    kind, text = l.rstrip('\n').split('\t'); n = seen[kind] = seen.get(kind, 0) + 1; rows.append(dict(kind=kind, text=text, test=n % 4 == 0, code=len(rows) % 3 == 1))
END = r'''
(async () => {
  engine = {settings: {context: 131072}, model: {file: 'a', thoughts: 'choice', weights: 35e9}};
  settings.think = settings.deep = true;
  console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(r => {
    settings.code = r.code;
    const x = fresh(), n = put(x, x.at, 'user', question(x, x.at, r.text, []));
    return {...r, site: !!n.site, messages: history(x, n.id), body: {thinking_budget: n.site ? THOUGHTS.page : THOUGHTS.deep, ...(sober(x, n.id) && {emoji: false}), ...(latin(x, n.id) && {foreign: false}), ...effort(n)}};
  })));
})();
'''
got = test_page.Page('run_script').run_script(END, rows, talks=True) if hasattr(test_page, 'Page') else None
with open(out, 'w', encoding='utf-8') as f:
    for r in got: f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(len(got), 'requests,', sum(r['test'] for r in got), 'of them for tests,', sum(r['site'] for r in got), 'pages,', sum(len(r['messages'][0]['content']) > len(r['text']) + 9 for r in got), 'with a note')
