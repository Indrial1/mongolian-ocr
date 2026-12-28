"""
Apply the cleaned spelling list (mongol_spelling_changes_clean.csv, rows with status=apply)
to a text: one standard Unicode spelling per word (ᠮᠤᠩᠭᠤᠯ / ᠮᠣᠩᠭᠤᠯ ... -> ᠮᠣᠩᠭᠣᠯ).
Whole words and stems before a suffix space (NNBSP) are replaced; FVS are ignored when matching.

  python apply_spelling.py spelling.csv in.txt out.txt
  (or: from apply_spelling import Speller; Speller(csv).fix(line))
"""
import csv, re, sys

from unicode_rules import standardize

FVS = re.compile('[\u180b\u180c\u180d\u180f]')
EDGE = re.compile(r'^([^\u180b-\u180f\u1820-\u18af\u202f]*)(.*?)([^\u180b-\u180f\u1820-\u18af\u202f]*)$', re.S)


def plain(w):
    return FVS.sub('', w)


class Speller:
    def __init__(self, path, statuses=('apply',)):
        self.map = {}
        for r in csv.DictReader(open(path, encoding='utf-8-sig')):
            if r.get('status', 'apply') in statuses and r['old word'] != r['new word']:
                self.map[plain(r['old word'])] = r['new word']
        self.changed = 0

    def word(self, tok):
        pre, core, post = EDGE.match(tok).groups()
        if not core:
            return tok
        new = self.map.get(plain(core))
        if new is None:
            stem, sep, rest = core.partition('\u202f')
            s2 = self.map.get(plain(stem)) if sep else None
            if s2 is None:
                return tok
            new = s2 + sep + rest
        if new != core:
            self.changed += 1
        return pre + new + post

    def fix(self, line):
        line, k = standardize(' '.join(self.word(t) for t in line.split(' ')))
        self.changed += k
        return line


if __name__ == '__main__':
    sp = Speller(sys.argv[1])
    with open(sys.argv[2], encoding='utf-8') as f, open(sys.argv[3], 'w', encoding='utf-8') as o:
        for l in f:
            o.write(sp.fix(l.rstrip('\n')) + '\n')
    print(f'{sp.changed} words changed ({len(sp.map)} spellings in the list)')
