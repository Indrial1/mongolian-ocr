"""Remove duplicate sites from websites.txt (same host = duplicate).
Keeps the first line for each host and the comment lines. Writes the file back
and prints which lines were removed.  Usage: python3 dedupe_sites.py websites.txt"""
import re, sys
from urllib.parse import urlparse

path = sys.argv[1] if len(sys.argv) > 1 else 'websites.txt'
lines = open(path, encoding='utf-8').read().splitlines()
seen = {}; keep = []; removed = []
for line in lines:
    m = re.search(r'https?://\S+', line)
    if not m:
        keep.append(line); continue
    u = urlparse(m.group(0))
    host = u.netloc.lower().removeprefix('www.')
    # the two IMU journals live on one host but are different sources
    key = host + ('/cmpn' if '/cmpn/' in u.path else '')
    if key in seen:
        removed.append(line.strip())
    else:
        seen[key] = line; keep.append(line)
open(path, 'w', encoding='utf-8').write('\n'.join(keep) + '\n')
print(len(seen), 'sites kept,', len(removed), 'duplicates removed')
for r in removed: print('  -', r)
