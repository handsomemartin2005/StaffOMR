"""Render the source XML with event identifiers in the blue channel for recovering glyph locations."""
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET
from staff_query_data import OUT,CORPUS,split

DEST=OUT/"repair_v1"
import os
MS = Path(os.environ.get("MUSESCORE_BIN", "C:/Program Files/MuseScore 4/bin/MuseScore4.exe"))


def source_pdf(name):
    return DEST/"render"/(name.replace("/","_")+".pdf")


def render():
    jobs=[]
    groups=split()
    for name in groups["train"]+groups["validation"]:
        pdf=source_pdf(name)
        if pdf.exists() and pdf.stat().st_size:continue
        pdf.parent.mkdir(parents=True,exist_ok=True)
        tree=ET.parse(CORPUS/(name+".musicxml"))
        notes=tree.findall(".//part/measure/note")
        if not any(n.find("rest") is not None for n in notes):continue
        for i,n in enumerate(notes,1):
            n.set("color",f"#{i:06x}")
        xml=pdf.with_suffix(".musicxml")
        tree.write(xml,encoding="utf-8",xml_declaration=True)
        jobs.append({"in":str(xml),"out":str(pdf)})
    for i in range(0,len(jobs),80):
        job=DEST/"render"/f"batch{i}.json"
        job.write_text(json.dumps(jobs[i:i+80]))
        subprocess.run([str(MS),"-j",str(job)],check=False,stdout=subprocess.DEVNULL)
        print(i+len(jobs[i:i+80]),len(jobs),flush=True)


if __name__=="__main__":render()
