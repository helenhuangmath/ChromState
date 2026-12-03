"""Write a PNG of the first page of each PDF, for showing figures on web pages.

    python tools/pdf_to_png.py OUTDIR file1.pdf [file2.pdf ...] [--width 1400 | --dpi 110]

``--width`` gives every PNG the same pixel width whatever the size of the PDF page (the
tutorial figures use 1400, like the ``chromstate views`` figures); ``--dpi`` renders at a
fixed resolution instead. Needs PyMuPDF (``pip install pymupdf``). Used by the tutorial
sources; the PDFs stay the figures ChromState writes.
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--width", type=int, default=None,
                    help="pixel width of every PNG; overrides --dpi")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()
    import fitz

    os.makedirs(args.outdir, exist_ok=True)
    for path in args.pdfs:
        with fitz.open(path) as doc:
            page = doc[0]
            if args.width:
                zoom = args.width / page.rect.width
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            else:
                pix = page.get_pixmap(dpi=args.dpi, alpha=False)
        name = args.prefix + os.path.splitext(os.path.basename(path))[0] + ".png"
        pix.save(os.path.join(args.outdir, name))


if __name__ == "__main__":
    main()
