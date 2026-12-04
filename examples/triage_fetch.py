"""Fetch public, priority-labeled Firefox bug summaries without account credentials."""
import argparse
import json
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import urlopen

COMPONENTS = ["Address Bar", "Bookmarks & History", "Downloads Panel", "New Tab Page",
              "PDF Viewer", "Session Restore", "Tabbed Browser", "Toolbars and Customization"]
DATA = Path("artifacts/triage_children/bugs.json")


def main(fresh=False, transfer=False, replication=False, standalone=False, transplant=False):
    records = []
    years=(2022,) if replication else ((2024,) if transfer else ((2026,) if fresh else (2023, 2025)))
    if standalone:
        years = (2021,)
    if transplant:
        years = (2020,)
    for year in years:
        for component in COMPONENTS:
            params = dict(product="Firefox", component=component, priority=["P1","P2","P3","P4","P5"],
                          creation_time=f"{year}-01-01", f1="creation_ts", o1="lessthan",
                          v1="2026-12-01" if fresh else f"{year+1}-01-01",
                          order="bug_id", limit=40 if transplant else 80 if (transfer or replication or standalone) else (50 if fresh else 150),
                          include_fields="id,summary,component,priority,creation_time")
            url = "https://bugzilla.mozilla.org/rest/bug?" + urlencode(params,doseq=True)
            for attempt in range(3):
                try:
                    with urlopen(url, timeout=45) as response:
                        rows = json.load(response)["bugs"]
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2)
            assert all(r["component"]==component and r["creation_time"].startswith(str(year))
                       and r["priority"] in params["priority"] for r in rows)
            records.extend(rows)
            print(year, component, len(rows), flush=True)
    DATA.parent.mkdir(parents=True,exist_ok=True)
    output=DATA.parent/"transfer_2024.json" if transfer else (DATA.parent/"2026.json" if fresh else DATA)
    if replication:
        output=DATA.parent/"donor_replication.json"
    if standalone:
        output=DATA.parent/"standalone_2021.json"
    if transplant:
        output=DATA.parent/"transplant_2020.json"
    output.write_text(json.dumps(records,ensure_ascii=True),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--fresh",action="store_true")
    group.add_argument("--transfer",action="store_true")
    group.add_argument("--replication",action="store_true")
    group.add_argument("--standalone",action="store_true")
    group.add_argument("--transplant",action="store_true")
    args=parser.parse_args()
    main(args.fresh,args.transfer,args.replication,args.standalone,args.transplant)
