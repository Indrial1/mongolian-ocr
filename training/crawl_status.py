"""Live overview of the site crawl.  watch -n 10 python3 ~/mongol/test/crawl_status.py"""
import re, glob, os
os.chdir(os.path.expanduser('~/mongol/test/sites'))
def mong(path):
    try: t = open(path, encoding='utf-8', errors='ignore').read()
    except FileNotFoundError: return 0
    return sum(1 for c in t if '\u1820' <= c <= '\u1842')
rows = []; tot = 0
for log in sorted(glob.glob('*.log')):
    s = log[:-4]
    lines = open(log, encoding='utf-8', errors='ignore').read().splitlines()
    page = next((re.match(r'\[(\d+)', l).group(1) for l in reversed(lines) if re.match(r'\[\d+', l)), '0')
    robots = sum('robots.txt' in l for l in lines)
    errors = sum(l.startswith('  skip ') and 'robots' not in l for l in lines)
    menk = os.path.getsize(s + '_menksoft.txt') if os.path.exists(s + '_menksoft.txt') else 0
    chars = mong(s + '.txt') + mong(s + '_unicode.txt')
    tot += chars
    state = 'done' if os.path.exists(s + '.done') else 'running'
    if state == 'done' and chars == 0:
        state = 'BLOCKED' if robots and page == '0' else 'empty'
    rows.append((s, state, page, chars, 'yes' if menk else '', robots, errors))
print(f"{'site':32} {'state':8} {'pages':>6} {'Mong. chars':>12} {'menk':>5} {'robots':>6} {'errors':>6}")
for s, st, p, c, m, r, e in rows:
    print(f"{s[:32]:32} {st:8} {p:>6} {c:>12,} {m:>5} {r:>6} {e:>6}")
print(f"\n{sum(r[1]=='done' for r in rows)} finished, {sum(r[1]=='running' for r in rows)} running, total {tot:,} Mongolian characters")
