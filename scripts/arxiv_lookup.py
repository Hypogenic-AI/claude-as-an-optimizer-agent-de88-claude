import sys, requests, xml.etree.ElementTree as ET, time
ns={'a':'http://www.w3.org/2005/Atom'}
def q(params):
    for _ in range(3):
        r=requests.get('http://export.arxiv.org/api/query',params=params,timeout=60)
        if r.status_code==200: return ET.fromstring(r.text)
        time.sleep(5)
mode=sys.argv[1]
if mode=='ids':
    root=q({'id_list':sys.argv[2],'max_results':100})
else:
    root=q({'search_query':sys.argv[2],'max_results':sys.argv[3] if len(sys.argv)>3 else 10,'sortBy':'relevance'})
for e in root.findall('a:entry',ns):
    i=e.find('a:id',ns).text.split('/abs/')[-1]
    t=' '.join(e.find('a:title',ns).text.split())
    p=e.find('a:published',ns).text[:10]
    s=' '.join(e.find('a:summary',ns).text.split())
    print(f"{i} | {p} | {t}\n   {s[:300] if mode!='ids' else s[:150]}")
