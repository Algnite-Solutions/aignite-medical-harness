"""Bounded PDF extraction executed inside the research container."""

import json
import sys

from pypdf import PdfReader, __version__


def main():
    reader = PdfReader(sys.argv[1])
    page = int(sys.argv[2])
    if not 1 <= page <= len(reader.pages):
        raise ValueError("PDF page is outside the document")
    text = reader.pages[page - 1].extract_text()
    print(json.dumps({"text": text, "parser": f"pypdf:{__version__}"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
