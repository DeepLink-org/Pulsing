Fonts used by the home page (docs/overrides/home.html)

The home page requests no font from a third party. It ships three subsets, each under
the SIL Open Font License 1.1; the license texts are next to them.

  manrope-latin.woff2          Manrope 4.505
                               https://github.com/google/fonts/tree/main/ofl/manrope
  jetbrains-mono-latin.woff2   JetBrains Mono 2.211
                               https://github.com/google/fonts/tree/main/ofl/jetbrainsmono
  noto-sans-sc-page.woff2      Noto Sans SC 2.004
                               https://github.com/google/fonts/tree/main/ofl/notosanssc

The first two hold Basic Latin, Latin-1, and the punctuation and symbols the page uses.
The third holds only the characters listed in noto-chars.txt: every non-ASCII character
of the home page, plus the strings the theme adds (header buttons, search, footer).

Rebuild the Chinese subset after a wording change, or a character that is not in the
list falls back to the system font. Add the new characters to noto-chars.txt, then, with
the variable source font from the link above and fontTools (pip install fonttools brotli):

  pyftsubset "NotoSansSC[wght].ttf" --output-file=noto-sans-sc-page.woff2 --flavor=woff2 \
    --text-file=noto-chars.txt \
    --layout-features=kern,liga,clig,calt,locl,ccmp,mark,mkmk,tnum,ss01 \
    --no-hinting --name-IDs=0,1,2,3,4,5,6,7,8,9,11,13,14 --drop-tables+=DSIG

The two Latin files are built the same way with

  --unicodes=U+0020-007E,U+00A0-00FF,U+0131,U+0152-0153,U+02C6,U+02DA,U+02DC,U+2000-200F,
  U+2011-206F,U+20AC,U+2122,U+2190-2199,U+2212,U+2264-2265,U+FEFF,U+FFFD

and do not depend on the page's text.

The files here are subsets produced with fontTools (pyftsubset): modified versions
under the terms of the license texts in this directory.
