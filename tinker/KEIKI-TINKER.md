# Keiki × Tinker: fine-tune and chat with your models from iMessage

**Goal:** text Keiki "fine-tune Qwen3.5-9B on no_robots for 50 steps". It starts the run in a Daytona sandbox, sends you a live-view link to the training logs, and when the run finishes you text "chat with the new model: …" and get answers from your own checkpoint.

**Approach (hybrid):**
* **Sampling and lookups → Tinker directly** through a new OpenAPI service, `tinker-openapi3.json`. That gives 7 read and sample tools and no infrastructure.
* **Training → the existing Daytona Live View service.** The agent runs a `tinker_cookbook` recipe in a sandbox and you watch its terminal.

Training stays in the sandbox because Tinker training is a Python SDK over tokenized tensors (`Datum`, `forward_backward`, futures, heartbeats). An LLM calling REST can't realistically drive it.

Verified on 2026-12-05 against the live API with both Tinker keys in Infisical `personal-keys` (`TINKER_API_KEY` and `TINKER_API_KEY_KEIKI`):
* `X-API-Key` works on every path in the spec.
* `Authorization: Bearer` gets a 401 on `/api/v1/*`.
* Chat with a `tinker://…/sampler_weights/epoch-03` checkpoint returned an answer.
* `/oai/api/v1/models` lists your sampler checkpoints.

**[unverified]** marks what isn't verified.

---

## 1. How it fits together

```
iMessage ─► Keiki agent ─┬─ Tinker service (X-API-Key) ─► tinker.thinkingmachines.dev/services/tinker-prod
                         │     chatWithModel, listSampleableModels, listBaseModels,
                         │     listTrainingRuns, getTrainingRun, listRunCheckpoints, listCheckpoints
                         │
                         └─ Daytona Live View service (existing) ─► sandbox
                               createSandbox → runCommand "pip install tinker-cookbook; nohup python -m tinker_cookbook.recipes.… &"
                               startDesktop + getLiveViewLink(6080) → you watch `tail -f train.log` live
                               The run writes checkpoints to Tinker. The Tinker service then sees them and can chat with them.
```

## 2. Setup checklist (about 2.5 h)

| # | Step | Time | Done when |
|---|---|---|---|
| 1 | ✅ Done 2026-12-05: `TINKER_API_KEY_KEIKI` (a key just for Keiki) saved in Infisical and pushed to Keiki (§2.1) | 5 min | `PUT …/secrets/TINKER_API_KEY_KEIKI` returned `{"status":"stored"}` |
| 2 | Import the raw URL of `tinker/tinker-openapi3.json` from this repo into Keiki as **Tinker**. Auth: Static headers, `X-API-Key` = `{{secret.TINKER_API_KEY_KEIKI}}` (Keiki rejects plain `{{NAME}}` with "use {{secret.NAME}}"). **Don't** bind this secret to a host (see Status) | 15 min | Tool list shows 7 operations |
| 3 | Text "list my tinker checkpoints", then "chat with my latest checkpoint: say hi" | 15 min | Real checkpoint IDs, then an answer |
| 4 | Get the Tinker key into the sandbox (§2.2). **This is the one real risk; test it first** | 30 min | `runCommand "test -n \"$TINKER_API_KEY\" && echo ok"` prints `ok` |
| 5 | Add the agent instructions (§3) to the system prompt | 15 min | — |
| 6 | Run the end-to-end test (§5) with `max_steps=20` on a small model | 45 min | New sampler checkpoint appears in `listCheckpoints` and answers in chat |
| 7 | Buffer for Keiki quirks | 25 min | — |

### 2.1 Push the secret
```sh
infisical run --projectId f5257982-1e7c-4409-bba5-f07d558b5241 --env dev -- sh -c '
  printf "{\"value\":\"%s\"}" "$TINKER_API_KEY_KEIKI" |
  curl -sS -X PUT https://onkeiki.com/api/v1/developer/secrets/TINKER_API_KEY_KEIKI \
    -H "Authorization: Bearer $KEIKI_API_KEY" -H "Content-Type: application/json" --data @-'
```

### 2.2 Getting the key into the sandbox (pick the first that works)
1. **Placeholder in the createSandbox body.** Pass `env: {"TINKER_API_KEY": "{{secret.TINKER_API_KEY_KEIKI}}"}`. **[unverified]** This only works if Keiki substitutes secrets in request *bodies* to `app.daytona.io` as well as in headers. Test: create the sandbox, then `runCommand 'echo ${#TINKER_API_KEY}'`. A length of 73 (the real key) means it worked. The literal `{{TINKER_API_KEY_KEIKI}}` (24 characters) means it didn't.
2. **Daytona volume (fallback, verified Daytona feature).** From your Mac, create a volume `keiki-secrets` once and write `tinker.env` into it with `TINKER_API_KEY=<value of TINKER_API_KEY_KEIKI>` from Infisical. Then have `createSandbox` mount it: `volumes: [{"volumeId": "<id>", "mountPath": "/secrets"}]`. Recipes start with `set -a; . /secrets/tinker.env; set +a`.
   * Trade-off: the agent can `cat` the file. Treat the sandbox as able to read the key. That is why Keiki gets its own key, `TINKER_API_KEY_KEIKI`, which you can revoke on its own.
3. **Ask Keiki** whether it can inject secrets as sandbox env vars natively (the same open question as #4 in the Daytona doc).

## 3. Agent instructions (append to the system prompt)

```
You can use Tinker (Thinking Machines) to sample from and fine-tune LLMs.

Talking to models (Tinker service):
- "what models / checkpoints do I have" → listCheckpoints (sampler ones are chat-able) or listSampleableModels.
- To chat, call chatWithModel with model = a tinker:// sampler path or a base model from listBaseModels
  (use the ":peft:<context>" name). Always send max_tokens >= 400 and reasoning_effort "low" unless asked;
  if content is null and finish_reason is "length", retry with double max_tokens. Reply with content only.
- "my latest model" = the newest sampler checkpoint in listCheckpoints.

Training (Daytona Live View service):
1. createSandbox with labels {"owner":"keiki","job":"tinker"}, cpu 2, memory 4, autoStopInterval 0,
   ttlMinutes 180, autoDeleteInterval 0, env {"TINKER_API_KEY":"{{secret.TINKER_API_KEY_KEIKI}}"} (or the volume from setup).
   Poll getSandbox until "started".
2. runCommand (timeout 600): "pip install -q tinker tinker-cookbook && mkdir -p /root/runs"
3. runCommand: "cd /root/runs && nohup python -m <RECIPE> <ARGS> log_path=/root/runs/<NAME> > /root/runs/<NAME>.log 2>&1 &"
   Recipes:
   - supervised chat SFT (default dataset no_robots): tinker_cookbook.recipes.sl_basic model_name=<model>
   - RL on arithmetic/gsm8k/math: tinker_cookbook.recipes.math_rl.train env=<arithmetic|gsm8k|math> model_name=<model> group_size=4 groups_per_batch=32
   Default model Qwen/Qwen3.5-4B. Always pass max_steps when the user names a size; default max_steps=50.
   NAME = <recipe>-<yyyymmdd-hhmm>, always new (an existing log_path makes the recipe stop and ask).
4. startDesktop, open a terminal showing the log:
   runCommand "DISPLAY=:0 nohup xfce4-terminal -e 'tail -f /root/runs/<NAME>.log' >/dev/null 2>&1 &"
   getLiveViewLink port 6080 expiresInSeconds 3600 → send "Training started. Watch: <url>/vnc.html?autoconnect=true&resize=scale&view_only=true"
5. Progress questions → runCommand "tail -n 20 /root/runs/<NAME>.log" and summarize step, loss/reward.
6. When the log shows the run finished (process gone: "pgrep -f tinker_cookbook" empty), call listCheckpoints,
   tell the user the new tinker:// sampler path, then deleteSandbox.
Never print TINKER_API_KEY or run env/printenv/cat on secret files. Max 1 training sandbox at a time.
```

## 4. Tools in `tinker-openapi3.json`

| operationId | Call | What it's for |
|---|---|---|
| `chatWithModel` | `POST /oai/api/v1/chat/completions` | Chat with a base model or `tinker://` checkpoint |
| `listSampleableModels` | `GET /oai/api/v1/models` | Your checkpoints that can be chatted with |
| `listBaseModels` | `GET /api/v1/get_server_capabilities` | 41 base models, with trainable/sampleable flags |
| `listTrainingRuns` | `GET /api/v1/training_runs` | Runs, with `last_request_time` (recent means still training) |
| `getTrainingRun` | `GET /api/v1/training_runs/{id}` | One run and its latest checkpoints |
| `listRunCheckpoints` | `GET /api/v1/training_runs/{id}/checkpoints` | All checkpoints of one run |
| `listCheckpoints` | `GET /api/v1/checkpoints` | All checkpoints, newest first |

Left out on purpose:
* Publish, unpublish, delete and set-TTL of checkpoints. These are destructive or make weights public. Add them later behind a confirmation step.
* The raw training routes (`forward_backward`, `optim_step`, futures). These are internal SDK routes with tensor bodies and aren't documented as a public REST API.

## 5. End-to-end test
1. "list my tinker checkpoints" → expect `sampler_weights/epoch-03` from run `3e0c6005…` (it exists today).
2. "chat with tinker://3e0c6005-d7cf-593c-9a8a-bbf30bf103f9:train:0/sampler_weights/epoch-03: say hi in 3 words" → a short answer.
3. "fine-tune Qwen3.5-4B with sl_basic for 20 steps" → watch link within about 2 min; loss lines in the stream.
4. Run finishes → the agent reports a new `tinker://…/sampler_weights/…` path and deletes the sandbox.
5. "chat with my latest model: …" → an answer from the new checkpoint.

## 6. Risks and open questions
* **Key in sandbox** (§2.2) is the only blocker for training. The read and sample half works without it.
* **Long runs and iMessage.** Keiki finishes its turn before a 30-minute run ends. **[unverified]** Whether it can text you when the run finishes. Until then, you ask "how's training?".
* **Daytona idle stop.** `autoStopInterval 0` is used because a background process may not count as activity **[unverified]**. `ttlMinutes 180` is the hard cost cap. Runs longer than 3 h need a larger TTL.
* **Costs.** Qwen3.5-4B and 9B are cheap per token. Free `Inkling-2-Mini:free` models can be trained, but its base ID can't be sampled; use the `:peft:65536:free` name. Several models retire on Dec 14, 2026 (Qwen3-8B, gpt-oss-20b, Inkling); don't make them the default.
* **Internal routes.** The `/api/v1/*` routes come from the SDK source and could change without notice. `/oai/api/v1` is documented (beta).

## Status (2026-12-05, set up through Keiki's web-app API)

**Done and verified:**
* Service **Tinker** is on agent *Dennis portfolio agent* (`4853b000-…`): connected, 7 tools, header `X-API-Key: {{secret.TINKER_API_KEY_KEIKI}}`, default permission allow.
* The agent's system prompt has a Tinker section plus a routing rule at the top. Without the rule, Keiki's front agent answered "chat with my latest checkpoint: say hi" itself instead of delegating to the worker.
* Agent turns through `POST https://onkeiki.com/api/v1/openai/chat/completions`:
  * "list my tinker checkpoints" listed the real checkpoints.
  * "chat with my latest checkpoint: say hi in 3 words" made the worker call `runs.listCheckpoints` and then `sample.chatWithModel` on `…/sampler_weights/epoch-03`, which replied "Hi there friend".

**Learned:**
* **Host binding breaks the service.** Binding `TINKER_API_KEY_KEIKI` to a host (`PUT /api/v1/developer/secrets/<name>/proxy` with body `{"proxy":{"host":"…"}}`) makes the service fail with "Secret … is host-bound and can't be sent as an MCP header". Service headers are added on Keiki's side and the model never sees them, so leave this secret unbound (`{"proxy":null}`). Use a *second*, host-bound secret only for sandbox env vars.
* **Daytona blocks Tinker.** From a Daytona sandbox on this account, `tinker.thinkingmachines.dev` fails with `Connection reset by peer`, while PyPI and Hugging Face return 200. The account's network tier only allows developer sites, so **the training half can't run in Daytona until Tinker is allowlisted or the tier is upgraded.**
* **No shell in Keiki.** Keiki's worker has no shell, only service calls (`mcp_execute`), so it can't run the Tinker SDK itself either.

**Training: next options**
1. Ask Daytona support to allowlist `tinker.thinkingmachines.dev`, or move to an unrestricted tier. Then §2.2 and §3 work as written.
2. Run a small launcher API on a box that can reach Tinker (Mac mini, Modal, Fly) with `POST /jobs` (recipe, model, max_steps) and `GET /jobs/{id}` (step, loss, final tinker:// path). Import its spec as a third service. Estimated 1.5 h.
