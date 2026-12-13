from __future__ import annotations
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from rebuttal_common import OUT,write_json

QUERIES=[
    "Learning Notation Graph Construction for Full-Pipeline Optical Music Recognition",
    "Toward a More Complete OMR Solution",
    "Unsupervised Domain Adaptation for Document Analysis of Music Score Images",
    "Adaptive image zoom-in with bounding box transformation for UAV object detection",
    "A holistic approach for image-to-graph application to optical music recognition",
    "Musigraph",
]


def fetch(pair):
    index,title=pair
    url="https://api.openalex.org/works?"+urllib.parse.urlencode({"search":title,"per-page":3})
    try:
        request=urllib.request.Request(url,headers={"User-Agent":"OMR-Research-Evidence/1.0"})
        with urllib.request.urlopen(request,timeout=60) as response:
            result=json.load(response)
        entries=[{"DOI":item.get("doi"),"title":item.get("title"),"author":[a["author"]["display_name"] for a in item.get("authorships",[])],"published":item.get("publication_year"),"URL":item.get("id"),"abstract_inverted_index":item.get("abstract_inverted_index"),"score":item.get("relevance_score"),"type":item.get("type"),"open_access":item.get("open_access")} for item in result["results"]]
        payload={"query":title,"url":url,"candidates":entries}
    except Exception as exc:
        payload={"query":title,"url":url,"error":repr(exc)}
    write_json(OUT/"B7"/f"openalex_prior_art_{index:02d}.json",payload)
    print(json.dumps({"query":title,"candidates":[{k:item[k] for k in ("DOI","title","published","score")} for item in payload.get("candidates",[])],"error":payload.get("error")},ensure_ascii=True),flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,enumerate(QUERIES)))
