# keiki-specs

OpenAPI 3 specs that give a [Keiki](https://onkeiki.com) agent tools, with plans for wiring them up.

| Service | Spec (import this raw URL in Keiki) | Plan |
|---|---|---|
| Tinker (Thinking Machines): chat with base models and fine-tuned checkpoints, list runs and checkpoints | [`tinker/tinker-openapi3.json`](tinker/tinker-openapi3.json) | [`tinker/KEIKI-TINKER.md`](tinker/KEIKI-TINKER.md) |

No keys live here. Every service authenticates with a Keiki secret placeholder such as `{{TINKER_API_KEY_KEIKI}}`.
