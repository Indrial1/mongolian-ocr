"""Grammar check for Mongolian case suffixes (traditional script, Unicode).

The case suffix after a word (separated by NNBSP U+202F) is chosen by two rules:
  1. vowel harmony: masculine stems (a, o, u) vs feminine stems (e, oe, ue, i only)
  2. the last letter of the stem: vowel, n, other consonant, r ...
On the printed page many suffix pairs look the same (e.g. ᠪᠠᠷ/ᠪᠡᠷ, ᠤᠨ/ᠦᠨ), so the
OCR cannot see the difference; these rules pick the right spelling.

fix_suffixes(text) -> (new_text, number_of_changes)
"""
import re

A, E, I, O, U, OE, UE, EE = (chr(c) for c in range(0x1820, 0x1828))
N, NG, B, P, Q, G, M, L, S, SH, T, D, CH, J, Y, R, W = (chr(c) for c in range(0x1828, 0x1839))
NNBSP, MVS = '\u202f', '\u180e'
VOWELS = set(A + E + I + O + U + OE + UE + EE)
LETTERS = set(chr(c) for c in range(0x1820, 0x1843))
FVS = set('\u180b\u180c\u180d\u180f')

def gender(stem):
    """'m' if the stem has a, o or u, else 'f' (stems with only i are feminine)."""
    return 'm' if any(c in A + O + U for c in stem) else 'f'

def last_letter(stem):
    for c in reversed(stem):
        if c in LETTERS:
            return c
    return ''

def s(*cs): return ''.join(cs)

# family -> function(stem) -> correct suffix ; members = every spelling we recognise
def _gen(st):     # genitive: vowel -> yin, n -> u/ue, other consonant -> un/uen
    c = last_letter(st)
    if c in VOWELS: return s(Y, I, N)
    m = gender(st) == 'm'
    return (U if m else UE) if c == N else (s(U, N) if m else s(UE, N))
def _acc(st):     # accusative: vowel -> yi, consonant -> i
    return s(Y, I) if last_letter(st) in VOWELS else I
def _dat(st):     # dative-locative: du/tu (t after b g q r s d t)
    c = last_letter(st); m = gender(st) == 'm'
    return s(T if c in B + G + Q + R + S + D + T else D, U if m else UE)
def _abl(st):     # ablative: acha / eche
    return s(A, CH, A) if gender(st) == 'm' else s(E, CH, E)
def _ins(st):     # instrumental: vowel -> bar/ber, consonant -> iyar/iyer
    m = gender(st) == 'm'
    if last_letter(st) in VOWELS: return s(B, A, R) if m else s(B, E, R)
    return s(I, Y, A, R) if m else s(I, Y, E, R)
def _com(st):     # comitative: tai / tei
    return s(T, A, I) if gender(st) == 'm' else s(T, E, I)
def _ref(st):     # reflexive possessive: vowel -> ban/ben, consonant -> iyan/iyen
    m = gender(st) == 'm'
    if last_letter(st) in VOWELS: return s(B, A, N) if m else s(B, E, N)
    return s(I, Y, A, N) if m else s(I, Y, E, N)

FAMILIES = {
    'genitive':     (_gen, [s(Y, I, N), U, UE, s(U, N), s(UE, N), O, OE, s(O, N), s(OE, N)]),
    'accusative':   (_acc, [s(Y, I), I]),
    'dative':       (_dat, [s(D, U), s(D, UE), s(T, U), s(T, UE), s(D, O), s(D, OE), s(T, O), s(T, OE)]),
    'ablative':     (_abl, [s(A, CH, A), s(E, CH, E)]),
    'instrumental': (_ins, [s(B, A, R), s(B, E, R), s(I, Y, A, R), s(I, Y, E, R)]),
    'comitative':   (_com, [s(T, A, I), s(T, E, I)]),
    'reflexive':    (_ref, [s(B, A, N), s(B, E, N), s(I, Y, A, N), s(I, Y, E, N)]),
}
MEMBER = {}
for fam, (fn, members) in FAMILIES.items():
    for x in members:
        MEMBER.setdefault(x, fam)

WORD = re.compile('([\u1820-\u1842\u180b-\u180f]+)' + NNBSP + '([\u1820-\u1842\u180b-\u180f]+)(?![\u1820-\u1842])')

# Only the vowel-harmony part is corrected: a/e, o/u/oe/ue inside the same suffix shape
# (ᠤᠨ/ᠦᠨ, ᠪᠠᠷ/ᠪᠡᠷ, ᠳᠤ/ᠳᠦ ...). These pairs look (almost) the same in print, so the OCR
# cannot tell them apart. Choices that are visible on the page (ᠶᠢᠨ/ᠤᠨ/ᠤ, ᠪᠠᠷ/ᠢᠶᠠᠷ,
# ᠳᠤ/ᠲᠤ, ᠢ/ᠶᠢ) are left alone: the OCR sees them, and words with a hidden n
# (ᠮᠣᠳᠣ(ᠨ) ᠪᠠᠷ) or loanwords make those rules unreliable.
_SKEL = str.maketrans({E: A, UE: U, OE: U, O: U})
LOAN = set(chr(c) for c in [0x1827, 0x182B] + list(range(0x1839, 0x1843)))


def harmony_safe(stem):
    """Stems whose gender we can trust: a native letter set and at least one a/o/u/e/oe/ue."""
    if any(c in LOAN for c in stem):
        return False
    return any(c in A + O + U + E + OE + UE for c in stem)


def fix_suffixes(text, families=None, stats=None, harmony_only=True):
    changes = 0
    def repl(m):
        nonlocal changes
        stem, suf = m.group(1), m.group(2)
        clean = ''.join(c for c in suf if c not in FVS)
        fam = MEMBER.get(clean)
        if not fam or (families and fam not in families):
            return m.group(0)
        want = FAMILIES[fam][0](stem)
        if stats is not None:
            stats.setdefault(fam, [0, 0])[0 if clean == want else 1] += 1
        if clean == want:
            return m.group(0)
        if harmony_only and (clean.translate(_SKEL) != want.translate(_SKEL) or not harmony_safe(stem)):
            return m.group(0)
        changes += 1
        return stem + NNBSP + want
    return WORD.sub(repl, text), changes

if __name__ == '__main__':
    import sys
    stats = {}; total = 0
    for path in sys.argv[1:]:
        for line in open(path, encoding='utf-8', errors='ignore'):
            total += fix_suffixes(line, stats=stats)[1]
    print(total, 'suffixes would be corrected (harmony only)')
    print(f"{'suffix':14}{'agrees':>9}{'differs':>9}  agreement")
    for fam, (ok, bad) in sorted(stats.items()):
        print(f"{fam:14}{ok:9}{bad:9}  {100*ok/max(1,ok+bad):6.2f}%")
