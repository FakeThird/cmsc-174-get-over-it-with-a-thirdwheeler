import sys, psutil

for p in psutil.process_iter(["name"]):
    if (p.info["name"] or "").lower() == sys.argv[1].lower():
        try: p.resume()
        except psutil.Error: pass