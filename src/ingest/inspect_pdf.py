import sys
import pymupdf4llm

pdf, page = sys.argv[1], int(sys.argv[2])
md = pymupdf4llm.to_markdown(pdf, pages=[page])
print(md)