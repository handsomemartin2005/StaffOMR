"""Offline regression check for the exported comparison page.

Run after render_eventnet_comparison.py. Chrome and the Python Playwright
package are required only for this browser check, not to use the report.
"""
import csv
from pathlib import Path
import re

from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"acl_release/results/eventnet_improvement"
ART=ROOT/"outputs/acl_transfer/eventnet_dual/display_check"
NAMES={"原 CNN":"grammar","ConvNeXt-lite":"grammar_modern","双路均值":"shared","双路分工":"dual","对调分工":"swap"}


def rows(name):
    with (BASE/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def check_value(txt,value):
    if value is None:
        assert txt=="—",txt
    else:
        assert abs(float(txt)-value)<.005000001,(txt,value)


def links():
    for name in ("README_zh.md","METHOD_zh.md"):
        doc=(BASE/name).read_text(encoding="utf-8")
        targets=re.findall(r"\]\(([^)]+)\)",doc)
        for p in targets:
            assert (BASE/p.split("#")[0]).is_file(),(name,p)
        assert doc.count("$$")%2==0 and doc.count(chr(96)*3)%2==0
        print(name,len(targets),"links")


def original(page):
    ref={}
    for name in ("olimpic_10page","olimpic_407page","olimpic_dev375"):
        for r in rows(name):
            if r["source_systems"]=="480" and r["steps"]=="120" and r["correction"]=="none":
                ref[r["panel"],r["shots"],r["setting"],r["arm"],r["training"]]=r
    checks=0
    unit=0
    for panel in ("test","dev","main"):
        page.select_option("#panel",panel)
        for k in (("5",) if panel=="dev" else ("1","10","20","5")):
            if panel!="dev":
                page.select_option("#shots",k)
            assert page.is_disabled("#shots")== (panel=="dev")
            for v in (("vsm","vsm4") if k=="5" else ("vsm",)):
                if k=="5":
                    page.select_option("#view",v)
                assert page.is_disabled("#view")== (k!="5")
                for metric in ("event_f1","pitch_f1","duration_f1","ser"):
                    page.select_option("#metric",metric)
                    tested=set()
                    cells=page.locator("#plot .chartrow").evaluate_all(
                        "rows=>rows.map(el=>[el.querySelector('strong').textContent,...[...el.querySelectorAll('b')].map(x=>x.textContent)])")
                    for name,l,r,delta in cells:
                        a=NAMES[name]
                        x,y=[float(ref[panel,k,v,a,m][metric]) for m in ("target_only","source_replay")]
                        for got,want in ((l,x),(r,y),(delta,y-x)):
                            check_value(got,want)
                        tested.add(a)
                        unit+=1
                    assert tested==set(NAMES.values())
                    g,b=[float(ref[panel,k,v,a,"source_replay"][metric]) for a in ("dual","grammar")]
                    check_value(page.locator("#insight .delta").text_content(),g-b)
                    checks+=1
    assert (checks,unit)==(48,240)
    print("Original grid",checks,"settings",unit,"rows")


def repair(page):
    table=rows("rest_repair")
    ref={(r["panel"],r["recipe"]+"/"+r["setting"],r["arm"],r["labels"]):r for r in table}
    assert len(ref)==len(table)==178
    runs=0
    used=set()
    for panel in ("main","test","dev"):
        for recipe in ("mixed5/vsm","mixed5/vsm4","target5/vsm","target50/hvsm4","target50/context",
                       "source/vsm","source/vsm4"):
            if panel=="dev" and recipe.startswith("source"):
                continue
            page.select_option("#recipe",recipe)
            page.select_option("#rPanel",panel)
            assert page.is_disabled("#recovery")== (not recipe.startswith("mixed5"))
            for policy in (("repaired","joint") if recipe.startswith("mixed5") else ("repaired",)):
                if policy=="joint" or recipe.startswith("mixed5"):
                    page.select_option("#recovery",policy)
                before="repaired" if policy=="joint" else "original"
                for metric in ("event_f1","rest_f1","note_f1","ser"):
                    page.select_option("#rMetric",metric)
                    arms=set()
                    values=page.locator("#rPlot tr").evaluate_all(
                        "rows=>rows.map(tr=>[tr.dataset.arm,...[...tr.cells].map(x=>x.textContent)])")
                    for a,name,x,y,d,c in values:
                        assert NAMES[name]==a
                        key=(panel,recipe,a,policy)
                        oldkey=(panel,recipe,a,before)
                        left=ref.get(oldkey)
                        right=ref[key]
                        v=float(right[metric])
                        z=float(ref[panel,recipe,"grammar",policy][metric])
                        check_value(x,float(left[metric]) if left else None)
                        check_value(y,v)
                        check_value(d,v-float(left[metric]) if left else None)
                        if a=="grammar":
                            assert c=="基准"
                        else:
                            check_value(c,v-z)
                        arms.add(a)
                        used.add(key)
                        if left:
                            used.add(oldkey)
                    assert arms=={k[2] for k in ref if k[:2]==(panel,recipe) and k[-1]==policy}
                    dx=page.locator("#reading .large").all_text_contents()
                    dual=float(ref[panel,recipe,"dual",policy][metric])
                    check_value(dx[0],dual-float(ref[panel,recipe,"dual",before][metric]))
                    check_value(dx[1],dual-float(ref[panel,recipe,"grammar",policy][metric]))
                    runs+=1
    assert used==set(ref) and runs==100
    print("Rest comparison",runs,"settings",len(used),"distinct score rows")


def routing(page):
    case_rows=rows("routing")
    values={(r["panel"],r["recipe"]+"/"+r["setting"],r["arm"]):r for r in case_rows}
    pairs={(r["panel"],r["recipe"]+"/"+r["setting"],r["baseline_arm"]):r
           for r in rows("routing_paired") if r["arm"]=="dual"}
    assert len(values)==len(case_rows)==60 and len(pairs)==50
    used=set()
    for panel in ("main","test","dev"):
        for setting in ("joint5/vsm","joint5/vsm4","source/vsm","source/vsm4"):
            if panel=="dev" and setting.startswith("source"):
                continue
            page.select_option("#routeCase",setting)
            page.select_option("#routePanel",panel)
            # Check the individual option, not the parent select (always enabled).
            assert page.locator("#routePanel option[value=dev]").evaluate(
                "option=>option.disabled && option.matches(':disabled')")==setting.startswith("source")
            cells=page.locator("#routeTable tr").evaluate_all(
                "rows=>rows.map(tr=>[tr.dataset.arm,...[...tr.cells].map(x=>x.textContent)])")
            assert len(cells)==6
            for a,label,n,score,gap,wins in cells:
                key=(panel,setting,a)
                ref=values[key]
                assert label=={"shared":"注意力前取平均","late_mean":"注意力后取平均"}.get(a,
                    next((k for k,v in NAMES.items() if v==a),None))
                used.add(key)
                check_value(score,float(ref["event_f1"]))
                assert n==ref["sei_reads"]
                if a=="dual":
                    assert gap==wins=="—"
                else:
                    check_value(gap,float(pairs[key]["delta_event_f1"]))
                    assert wins==" / ".join(pairs[key]["work_"+s] for s in ("wins","ties","losses"))
            info=page.locator("#routeNote").text_content()
            assert "有 "+pairs[panel,setting,"late_mean"]["work_wins"]+" 部" in info
    assert used==set(values)
    page.select_option("#routeCase","source/vsm")
    assert page.input_value("#routePanel")=="main"
    page.select_option("#routeCase","joint5/vsm")
    page.select_option("#routePanel","test")
    print("Readout grid",len(used),"rows and",len(pairs),"paired differences")


def other(page):
    original=rows("olimpic_407page")
    zeus={int(r["shots"]):r for r in original if r["arm"]=="zeus"}
    ref={r["run"]:r for r in original}
    rows_old=["480-0-0-source-vsm4-none-dual","480-5-120-target_only-vsm-none-dual",
              "480-5-120-source_replay-vsm-none-dual","480-5-120-target_only-vsm4-none-dual",
              "480-5-120-source_replay-vsm4-none-dual","480-50-720-target_only-hvsm4-none-dual"]
    rr={(r["recipe"],r["setting"],r["labels"]):r for r in rows("rest_repair")
        if r["panel"]=="test" and r["arm"]=="dual"}
    pairs=[(ref[k],int(ref[k]["shots"])) for k in rows_old]
    for k,v,mode,n in (("source","vsm4","repaired",0),("mixed5","vsm","repaired",5),
                       ("mixed5","vsm","joint",5),("mixed5","vsm4","repaired",5),
                       ("mixed5","vsm4","joint",5),("target50","hvsm4","repaired",50),
                       ("target50","context","repaired",50)):
        pairs.append((rr[k,v,mode],n))
    screen=page.locator("#zeus tr").evaluate_all("rows=>rows.map(row=>[...row.cells].slice(1).map(el=>el.textContent))")
    for (r,k),cells in zip(pairs,screen,strict=True):
        for txt,value in zip(cells,[r["event_f1"],zeus[k]["event_f1"],r["ser"],zeus[k]["ser"]],strict=True):
            check_value(txt,float(value))
    domains={r["dataset"]:r for r in rows("cross_dataset_10units") if r["arm"]=="dual"}
    data=page.locator("#dx .datarow").evaluate_all("rows=>rows.map(row=>[...row.children].map(x=>x.textContent))")
    assert len(data)==8
    for name,cnn,_,dual,gap,wins in data:
        r=domains[name.replace("Koželuh","Kozeluh")]
        check_value(dual,float(r["score"]))
        check_value(gap,float(r["delta_vs_cnn"]))
        check_value(cnn,float(r["score"])-float(r["delta_vs_cnn"]))
        assert wins==" / ".join(r["unit_"+k] for k in ("wins","ties","losses"))
    print("Third-party comparison",len(screen),"rows and",len(data),"domain rows")


def verify():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ART.mkdir(exist_ok=True,parents=True)
    links()
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="chrome",headless=True)
        page=browser.new_page(viewport={"width":1400,"height":920},locale="zh-CN")
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.on("request",lambda r:errors.append(r.url) if not r.url.startswith("file://") else None)
        page.goto((BASE/"compare.html").as_uri())
        assert not errors,errors
        for url in page.locator("a").evaluate_all("a=>a.map(x=>x.getAttribute('href'))"):
            assert (page.locator(url).count()==1 if url.startswith("#") else (BASE/url).is_file()),url
        page.screenshot(path=ART/"desktop.png")
        original(page)
        repair(page)
        routing(page)
        other(page)
        page.select_option("#rPanel","test")
        page.select_option("#rMetric","event_f1")
        page.select_option("#recipe","mixed5/vsm4")
        page.select_option("#recovery","joint")
        page.select_option("#panel","test")
        page.select_option("#metric","event_f1")
        page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
        for width in (1400,1024,820,768,680,571,480,390,360,320):
            page.set_viewport_size({"width":width,"height":880})
            issues=page.evaluate("""()=>{
                const nodes=[...document.querySelectorAll('body,header,section,.plate,.overflow,.tr,.dx,td,footer,.reading,nav')];
                return nodes.filter(n=>n.scrollWidth>n.clientWidth+1).map(n=>[n.tagName,n.id,n.className,n.scrollWidth,n.clientWidth])
                }""")
            assert not issues,(width,issues)
            if width in (1400,390,320):
                page.screenshot(path=ART/f"test_{width}.png")
                page.locator("#routing").screenshot(path=ART/f"routing_{width}.png")
                page.evaluate("window.scrollTo({top:0,behavior:'instant'})")
            if width==390:
                page.screenshot(path=ART/"phone.png",full_page=True)
        assert not errors,errors
        browser.close()
    print("Offline page verified at ten viewport widths. No external requests or browser errors.")


if __name__=="__main__":
    verify()
