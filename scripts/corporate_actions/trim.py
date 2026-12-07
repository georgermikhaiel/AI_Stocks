import datetime as dt, glob, json, os, sys
cut = dt.date(2026, 7, 10); dropped = kept = 0
for f in glob.glob(os.path.join(sys.argv[1], "*.json")):
    j = json.load(open(f))
    rows = []
    for r in j["rows"]:
        d = dt.datetime.strptime(r["exOrEffDate"], "%m/%d/%Y").date()
        if d < cut: rows.append(r); kept += 1
        else: dropped += 1
    j["rows"] = rows
    json.dump(j, open(f, "w"), indent=1, sort_keys=True)
print(f"nasdaq rows kept {kept}, dropped (ex-date >= {cut}) {dropped}")
