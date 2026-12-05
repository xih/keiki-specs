# Weights viz

Text Keiki a prompt and get back a link whose preview is a 10-second heatmap video of how that prompt moves a model's weights.

1. **Inference:** [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) answers the prompt. It's Hugging Face's own model, Apache-2.0.
2. **Training:** 12 plain SGD steps (lr 3e-3, gradient clipping at 1.0) on the conversation, i.e. the prompt plus the model's answer.
3. **Measurement:** after each step, ‖W_k − W_0‖ for every q/k/v/o/gate/up/down matrix in all 32 layers. W_0 is read back from the original safetensors file.
4. **Rendering:** PIL frames, then H.264. The colour scale tops out at the 98th percentile with gamma 0.6, using the purple-to-orange palette.
5. **Output:** `card.html` with `og:video`, `og:image` and a refresh to `report.html`.

Runs on Fly (`keiki-weights-viz`, a performance-4x machine with 8 GB in sjc). It stops when idle and starts on the next request. Outputs live on the `viz_data` volume. A warm call takes about 25 s; a cold one about 50 s.

| | |
|---|---|
| Spec for Keiki | `weights-viz-openapi3.json`. Use the header `Authorization: Bearer {{secret.WEIGHTS_VIZ_TOKEN}}` |
| Deploy | `fly deploy --remote-only --depot=false`. Depot's push timed out on the torch layer. Before deploying, copy `ABCDiatypeVariable-Regular.ttf` into `fonts/`; it's a local trial font and isn't in git. |
| Local test | `uv run --with-requirements requirements.txt --with torch python local_test.py "<prompt>" <out_dir>` |

## Keiki wiring (agent "Dennis portfolio agent")
- Service **Weights Viz**: imports this spec, uses the header `Authorization: Bearer {{secret.WEIGHTS_VIZ_TOKEN}}`, default permission allow.
- Trigger: text `weights: <prompt>`.
- Routing: the system prompt's first rule tells Keiki's front agent to forward the *whole* message, `weights:` prefix included, to the worker. When it stripped the prefix, the worker just answered the question and never called the tool.
- Reply: the card URL alone on the first line, so iMessage builds the preview, then one short line.
- Verified on 2026-12-05 through `POST /api/v1/openai/chat/completions` with two prompts, plus a regression check of the Tinker chat.
- **Silent-reply trap (fixed 2026-12-05):** on iMessage a long tool call triggers Keiki's automatic progress message ("I'm sending your weights viz request through now…"). After that, a final reply that repeats the worker's result word for word is dropped by `suppress_tool_output_echo`, and the user gets nothing. The fix: the worker returns labelled fields (`CARD_URL=…; BIGGEST=…; MODEL_REPLY=…`), and the front agent writes its own reply: the URL, a blank line, then one sentence.
- **iMessage previews (corrected 2026-12-05):** Keiki's agent delivers its **final answer text** split at blank lines into separate messages, and only links delivered that way get a rich preview. Links sent with the `reply` tool, even a bare URL, arrive as plain blue text with no preview. (Checked across 15 links in traces against Dennis's phone.) So the prompt's LINK RULE says: put each URL as its own paragraph of the final text, at most 3 paragraphs, and never send a URL with `reply`. The worker returns `SEND_1=…; SEND_2=…; FACT=…`, and the front agent writes its own sentence, so Keiki's echo suppression doesn't drop the answer.
- The `/r/...` routes answer `HEAD` as well as `GET`, because link-preview fetchers send `HEAD` first. Range requests return 206.
