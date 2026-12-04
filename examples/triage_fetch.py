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


def main(fresh=False):
    records = []
    for year in ((2026,) if fresh else (2023, 2025)):
        for component in COMPONENTS:
            params = dict(product="Firefox", component=component, priority=["P1","P2","P3","P4","P5"],
                          creation_time=f"{year}-01-01", f1="creation_ts", o1="lessthan",
                          v1="2026-12-01" if fresh else f"{year+1}-01-01",
                          order="bug_id", limit=50 if fresh else 150,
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
    output=DATA.parent/"2026.json" if fresh else DATA
    output.write_text(json.dumps(records,ensure_ascii=True),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh",action="store_true")
    main(parser.parse_args().fresh)
