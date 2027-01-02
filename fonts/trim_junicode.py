"""
Makes the two small Junicode files the site loads from the complete font beside this script.

The complete font is 1.1 MB: every weight and width, and thousands of medieval letters.
The site uses one weight and width for headings, and one width for formulas and drawings.

To add characters or features, change the lists below and run, from the top of the repository:

    pip install fonttools brotli
    python fonts/trim_junicode.py

Junicode is by Peter S. Baker, under the SIL Open Font License 1.1, which allows changed
copies under the same licence and reserves no font name. The copyright and licence stay
inside each file. https://github.com/psb1558/Junicode-font
"""

from io import BytesIO
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

COMPLETE = Path(__file__).parent / "JunicodeVF-Roman.woff2"
OUT = Path(__file__).parents[1] / "bhuv-webpage" / "static" / "fonts"

GREEK = range(0x370, 0x400)
PUNCTUATION_ARROWS_AND_MATHS = range(0x2000, 0x2400)
SHAPES_AND_SYMBOLS = range(0x2500, 0x2800)
LIGATURES = range(0xFB00, 0xFB07)
SHARED = [GREEK, PUNCTUATION_ARROWS_AND_MATHS, SHAPES_AND_SYMBOLS, LIGATURES]

# Every European language in Latin letters, and Vietnamese and Pinyin.
HEADINGS = [range(0x20, 0x250), range(0x2B0, 0x370), range(0x1E00, 0x1F00), *SHARED]
# Western and Central European letters, and the accents used in formulas.
MATHS = [range(0x20, 0x180), range(0x2C6, 0x2DE), range(0x300, 0x332), range(0x1E80, 0x1E86), range(0x1EF2, 0x1EF4), *SHARED]

FEATURES = [
    # On without asking: kerning, accents, ligatures, letters that change beside others.
    *("kern", "mark", "mkmk", "ccmp", "locl", "liga", "clig", "calt", "rlig", "rclt"),
    # Numbers, fractions, and raised or lowered characters.
    *("lnum", "onum", "pnum", "tnum", "zero", "frac", "numr", "dnom", "sups", "subs", "sinf", "ordn", "case"),
]


def trim(name: str, characters: list[range], axes: dict[str, float]) -> None:
    font = instantiateVariableFont(TTFont(COMPLETE), axes)
    # Saved and opened again, because the subsetter can't read a font that was only just changed.
    font.flavor = None
    copy = BytesIO()
    font.save(copy)
    copy.seek(0)
    font = TTFont(copy)

    options = Options(layout_features=FEATURES, name_IDs=["*"], notdef_outline=True)
    subsetter = Subsetter(options)
    subsetter.populate(unicodes=[code for block in characters for code in block])
    subsetter.subset(font)
    font.flavor = "woff2"
    font.save(OUT / name)
    print(f"{name}: {(OUT / name).stat().st_size:,} bytes, {len(font.getBestCmap())} characters")


# Bold and slightly narrow, the only style headings have. base.css names the same numbers.
trim("Junicode-Headings.woff2", HEADINGS, {"wght": 700, "wdth": 80, "ENLA": 0})
# Every weight at normal width.
trim("Junicode-Maths.woff2", MATHS, {"wdth": 100, "ENLA": 0})
