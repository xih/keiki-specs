import json, sys, time
from pathlib import Path
import pipeline, render_activations
t = time.time(); r = pipeline.run_activations(sys.argv[1]); t1 = time.time()
render_activations.render(r, Path(sys.argv[2])); t2 = time.time()
Path(sys.argv[2], "result.json").write_text(json.dumps(r))
print(json.dumps({"tokens": len(r["tokens"]), "model_s": round(t1 - t, 1), "render_s": round(t2 - t1, 1),
                  "top": [(n["layer"], n["neuron"], round(n["peak"], 1), n["token"], n["top_tokens"]) for n in r["neurons"][:6]]}))
