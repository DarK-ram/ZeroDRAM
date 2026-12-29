import json, subprocess, sys, time
sys.path.insert(0, '.')
import test_reader as t
page = ['The bridge over the river was opened in the year 1874. The engineer was Clara Benz, and it is', 'made of iron and of something else that nobody has written down in any of the documents of the', 'town. It is 312 metres long, and 26 lamps stand on it.', '', 'In 1901 a tram came. Its rails are still there.'] * 6
open('x.pdf', 'wb').write(t.pdf([page] * 24))
for words in (['x.pdf'], ['--page', '3'], ['--ready']):
    begin = time.time()
    r = subprocess.run([t.READER, *words], stdin=open('x.pdf', 'rb'), capture_output=True)
    print(words, r.returncode, round(time.time() - begin, 2), 's', len(r.stdout), r.stdout[:1200], r.stderr[-300:])
