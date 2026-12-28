"""
Fixed rules for spellings that look exactly the same in print but are different Unicode.
Used on OCR output (correct_text.py) and on training text (apply_spelling.py), so the model
learns one spelling and the spellchecker writes the same one.

  1. accusative ᠶᠢ after the suffix space: ᠵᠢ -> ᠶ᠋ᠢ   (ᠶ with FVS1 is drawn like ᠵ;
     ᠵᠢ is never a suffix), same for genitive ᠵᠢᠨ -> ᠶ᠋ᠢᠨ
  2. reflexive / instrumental after a consonant: ᠵᠶ᠋ᠠᠨ ᠵᠶ᠋ᠡᠨ ᠵᠶ᠋ᠠᠷ ᠵᠶ᠋ᠡᠷ -> ᠢ᠋ᠶ᠋ᠠᠨ ...
     (old encoding wrote the initial ᠢ᠋ of the suffix as ᠵ)
  3. Chinese loan syllables with -eng: consonant + ᠸ + ᠩ -> consonant + ᠧ + ᠩ (ᠹᠸᠩ -> ᠹᠧᠩ, fENg)
  4. dative/locative after a word ending in ᠪ ᠭ ᠰ ᠳ ᠷ ("BGSDR"): suffix ᠳ -> ᠲ
     (ᠭᠡᠷ ᠳᠦ -> ᠭᠡᠷ ᠲᠦ, ᠤᠯᠤᠰ ᠳᠡᠬᠢ -> ᠤᠯᠤᠰ ᠲᠡᠬᠢ). Only suffixes after the suffix space:
     inside a word ᠭᠳ is normal (passive -ᠭᠳᠠ-: ᠬᠣᠯᠪᠣᠭᠳᠠᠯ, ᠮᠡᠳᠡᠭᠳᠡᠯ).
  5. the other way round: after a vowel or a soft consonant ᠨ ᠮ ᠯ ᠩ (and ᠶ): suffix ᠲ -> ᠳ
     (ᠠᠵᠢᠯ ᠲᠤ -> ᠠᠵᠢᠯ ᠳᠤ, ᠨᠡᠷ᠎ᠡ ᠲᠦ -> ᠨᠡᠷ᠎ᠡ ᠳᠦ). Foreign-word letters (ᠲ ᠺ ᠹ ᠸ ...) are left alone.
     Same suffixes as rule 4; the comitative ᠲᠠᠢ/ᠲᠡᠢ is always ᠲ and is not touched.
"""
import re

N = "\u202f"
L = "[\u1820-\u1842\u180b-\u180d]"            # letters + FVS: "the word goes on"
CONS = "[\u1828-\u1842]"                       # consonants (incl. foreign-word letters)
RULES = [
    (re.compile(N + "\u1835\u1822(\u1828?)(?!" + L + ")"), N + "\u1836\u180b\u1822\\1"),
    (re.compile(N + "\u1835\u1836\u180b([\u1820\u1821])([\u1828\u1837])(?!" + L + ")"),
     N + "\u1822\u180b\u1836\u180b\\1\\2"),
    (re.compile("(" + CONS + ")\u1838\u1829"), "\\1\u1827\u1829"),
    (re.compile("([\u182a\u182d\u1830\u1833\u1837][\u180b-\u180d]?)" + N + "\u1833[\u180b-\u180d]?"
                "(?=(?:[\u1824\u1826](?:\u1837|\u1828\u1822)?|[\u1820\u1821]\u182c\u1822)(?!" + L + "))"),
     "\\1" + N + "\u1832"),
    (re.compile("([\u1820-\u1827\u1828\u1829\u182e\u182f\u1836][\u180b-\u180e]?)" + N + "\u1832"
                "(?=(?:[\u1824\u1826](?:\u1837|\u1828\u1822)?|[\u1820\u1821]\u182c\u1822)(?!" + L + "))"),
     "\\1" + N + "\u1833"),
]


def standardize(text):
    """Returns (text, number of changes)."""
    n = 0
    for rx, rep in RULES:
        text, k = rx.subn(rep, text)
        n += k
    return text, n


if __name__ == "__main__":
    for t in ["ᠵᠡᠷᠭᠡ\u202fᠵᠢ", "ᠮᠣᠷᠢ\u202fᠵᠢᠨ ᠵᠢᠯ", "ᠭᠡᠷ\u202fᠵᠶ᠋ᠡᠨ", "ᠠᠷᠭ᠎ᠠ\u202fᠵᠶ᠋ᠠᠷ", "ᠹᠸᠩ ᠮᠸᠩ ᠸᠠᠩ ᠡᠸᠩ", "ᠵᠢᠷᠭᠤᠭ᠎ᠠ",
              "ᠭᠡᠷ\u202fᠳᠦ ᠤᠯᠤᠰ\u202fᠳᠡᠬᠢ ᠪᠢᠴᠢᠭ᠌\u202fᠳ᠋ᠡᠬᠢ ᠨᠠᠳᠠ\u202fᠳᠤ ᠬᠣᠯᠪᠣᠭᠳᠠᠯ ᠭᠡᠷ\u202fᠳᠦᠨᠢ",
              "ᠠᠵᠢᠯ\u202fᠲᠤ ᠨᠡᠷ᠎ᠡ\u202fᠲᠦ ᠪᠡᠭᠡᠵᠢᠩ\u202fᠲᠤ ᠨᠠᠳᠠ\u202fᠲᠠᠢ ᠲᠸᠺᠰᠲ\u202fᠲᠤ ᠬᠣᠲᠠ\u202fᠲᠤᠷ"]:
        print(repr(t), "->", repr(standardize(t)[0]))
