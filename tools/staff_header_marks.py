"""Read independent key-signature glyph extents from MUSCIMA++ instance links."""
from xml.etree import ElementTree as ET
from staff_query_data import ROOT


def page_marks(name):
    path=ROOT/"data/muscima_pp/MUSCIMA-pp_v2.0/v2.0/data/annotations"/(name+".xml")
    nodes={int(n.findtext("Id")):n for n in ET.parse(path).getroot()}
    result=[]
    for n in nodes.values():
        if n.findtext("ClassName")!="keySignature":continue
        linked=[nodes[int(i)] for i in n.findtext("Outlinks","").split()]
        staff=next((v for v in linked if v.findtext("ClassName")=="staff"),None)
        if staff is None:continue
        top=float(staff.findtext("Top"));bottom=top+float(staff.findtext("Height"))
        marks=[]
        for v in linked:
            cls=v.findtext("ClassName")
            if cls not in ("accidentalSharp","accidentalFlat"):continue
            l,t,w,h=[float(v.findtext(k)) for k in ("Left","Top","Width","Height")]
            marks.append((l+w/2,t+h/2,l+w,1 if cls=="accidentalSharp" else -1))
        if marks:result.append(((top+bottom)/2,sorted(marks)))
    return result


def local_marks(groups,g,k,first_x):
    if not k:return []
    left,mid,scale,_=g
    for m,marks in sorted(groups,key=lambda v:v[1][0][0]):
        if abs(m-mid)*scale>6 or len(marks)!=abs(k) or any(s!=k//abs(k) for x,y,r,s in marks):continue
        if (marks[-1][0]-left)*scale>first_x+4:continue
        return [((x-left)*scale,(y-mid)*scale+64,(r-left)*scale) for x,y,r,s in marks]
    return []
