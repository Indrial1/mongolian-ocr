"""Repair brackets in OCR output: an opening bracket must match its closing one.

The model often reads '(' as '《' (they look alike in a vertical column), so we get
'《 60 )'. Rules, per column:
  - '《 (' (two openers in a row)  -> keep only the last
  - pair with only a number inside -> ( 60 )        (page numbers, list numbers)
  - mismatched pair                -> the opener follows the closer: 《 x ) -> ( x )
  - opener with only a number after it and no closer -> ( 103 )
"""
import re

OPEN, CLOSE = "(《〔", ")》〕"
MATCH = dict(zip(OPEN, CLOSE))
FULL = str.maketrans({"（": "(", "）": ")"})
NUMBER = re.compile(r"^[\s0-9᠐-᠙.,\-–/%]+$")


def fix_brackets(line):
    line = line.translate(FULL)
    line = re.sub(rf"[{OPEN}]\s*(?=[{OPEN}])", "", line)          # 《 (  ->  (
    s, stack = list(line), []
    for i, ch in enumerate(s):
        if ch in OPEN:
            stack.append(i)
        elif ch in CLOSE and stack:
            j = stack.pop()
            inner = "".join(s[j + 1:i])
            if inner.strip() and NUMBER.match(inner):
                s[j], s[i] = "(", ")"
            elif MATCH[s[j]] != ch:
                s[j] = OPEN[CLOSE.index(ch)]
    out = "".join(s)
    for j in reversed(stack):                                       # openers left without a closer
        rest = out[j + 1:]
        if rest.strip() and NUMBER.match(rest):
            out = out[:j] + "(" + rest.rstrip() + " )"
    return out


if __name__ == "__main__":
    for t in ["ᠪᠣᠯ …… 《 60 )", "ᠬᠡᠯ ᠁ 《 103", "ᠲ᠂ ᠬᠡᠪᠯᠡᠯ 《 ( 19 )", "《ᠨᠣᠮ》 ᠤᠨ", "ᠪᠢ ( ᠮᠣᠷᠢ 》 ᠤᠨ", "( 109 )", "ᠡ 《 ᠬᠡᠯ )", "x ( 12 》"]:
        print(f"{t!r:35} -> {fix_brackets(t)!r}")
