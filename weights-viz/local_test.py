import json, sys, time
from pathlib import Path
import pipeline, render
t = time.time(); r = pipeline.run(sys.argv[1]); t1 = time.time()
render.render(r, Path(sys.argv[2])); t2 = time.time()
print(json.dumps({"reply": r["reply"][:200], "losses": [round(x, 3) for x in r["losses"]], "model_s": round(t1 - t, 1), "render_s": round(t2 - t1, 1)}))
