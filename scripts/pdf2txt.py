import sys
from pypdf import PdfReader
for f in sys.argv[1:]:
    r=PdfReader(f); out=f.replace('papers/','papers/text/').replace('.pdf','.txt')
    open(out,'w').write('\n'.join((p.extract_text() or '') for p in r.pages))
    print(out,len(r.pages))
