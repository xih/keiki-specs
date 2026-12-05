"""Run a prompt through SmolLM2-360M-Instruct and measure how its weights move.

1. Inference: the model answers the prompt (greedy).
2. Training: a few plain SGD steps on the conversation (prompt + answer).
3. After each step, ||W_k - W_0||_F for every q/k/v/o/gate/up/down matrix in every layer.
"""

import threading

import numpy as np

MODEL_ID = "HuggingFaceTB/SmolLM2-360M-Instruct"
MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
PARENT = {m: ("self_attn" if m in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp") for m in MODULES}

_lock = threading.Lock()
_state = {}


def _load():
    if _state:
        return _state
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    # The original weights stay on disk; W_0 is read back from here, so no second copy sits in memory.
    weights_file = hf_hub_download(MODEL_ID, "model.safetensors")
    _state.update(torch=torch, tok=tok, model=model, original=safe_open(weights_file, framework="pt"))
    return _state


def _name(layer, module):
    return f"model.layers.{layer}.{PARENT[module]}.{module}.weight"


def _reset(s, targets):
    """Put the published weights back (a weights run leaves the copy in memory trained)."""
    torch, original = s["torch"], s["original"]
    with torch.no_grad():
        for row, m in zip(targets, MODULES):
            for l, p in enumerate(row):
                p.copy_(original.get_tensor(_name(l, m)).to(p.dtype))
                p.requires_grad_(False)


def _targets(model):
    params = dict(model.named_parameters())
    n_layers = model.config.num_hidden_layers
    return [[params[_name(l, m)] for l in range(n_layers)] for m in MODULES]


def run(prompt: str, steps: int = 12, lr: float = 3e-3, max_new_tokens: int = 64) -> dict:
    with _lock:
        s = _load()
        torch, tok, model, original = s["torch"], s["tok"], s["model"], s["original"]
        n_layers = model.config.num_hidden_layers
        params = dict(model.named_parameters())
        targets = [[params[_name(l, m)] for l in range(n_layers)] for m in MODULES]

        _reset(s, targets)

        model.eval()
        chat = [{"role": "user", "content": prompt}]
        enc = tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(enc, attention_mask=torch.ones_like(enc), max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        reply = tok.decode(out[0, enc.shape[1]:], skip_special_tokens=True).strip()

        ids = tok.apply_chat_template(chat + [{"role": "assistant", "content": reply}], return_tensors="pt")
        for p in model.parameters():
            p.requires_grad_(False)
        flat = [p for row in targets for p in row]
        for p in flat:
            p.requires_grad_(True)

        def deltas():
            g = np.zeros((len(MODULES), n_layers), dtype=np.float64)
            with torch.no_grad():
                for i, m in enumerate(MODULES):
                    for l in range(n_layers):
                        w0 = original.get_tensor(_name(l, m)).float()
                        g[i, l] = torch.linalg.norm(targets[i][l] - w0).item()
            return g

        grids, losses = [deltas()], []
        model.train()
        for _ in range(steps):
            loss = model(ids, labels=ids).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flat, 1.0)
            with torch.no_grad():
                for p in flat:
                    p.add_(p.grad, alpha=-lr)
                    p.grad = None
            losses.append(loss.item())
            grids.append(deltas())
        with torch.no_grad():
            losses.append(model(ids, labels=ids).loss.item())
        model.eval()
        return {
            "model": MODEL_ID, "prompt": prompt, "reply": reply, "steps": steps, "lr": lr,
            "tokens": int(ids.shape[1]), "modules": MODULES, "losses": losses,
            "grids": np.stack(grids).tolist(),
        }


MARKER = "\u0000PROMPT\u0000"
CANDIDATES_PER_TOKEN = 40


def _token_label(tok, i):
    text = tok.decode([i])
    text = text.replace("\n", "\\n").replace("\t", "\\t")
    return text.strip() or "space"


def run_activations(prompt: str) -> dict:
    """One forward pass (inference only) on the prompt inside the chat template.

    Records, for the prompt's own tokens:
      layer_token[l][t]  ||MLP output|| of layer l at token t (how much that layer writes for the word)
      neurons            the MLP neurons (input to down_proj) that fire hardest, and on which words
      running            for each token t, the top neurons over tokens <= t (for the live panel)
    """
    with _lock:
        s = _load()
        torch, tok, model = s["torch"], s["tok"], s["model"]
        _reset(s, _targets(model))
        model.eval()

        text = tok.apply_chat_template([{"role": "user", "content": MARKER}], add_generation_prompt=True, tokenize=False)
        before, after = text.split(MARKER)
        pre = tok(before, add_special_tokens=False)["input_ids"]
        mid = tok(prompt, add_special_tokens=False)["input_ids"]
        post = tok(after, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([pre + mid + post])
        a, b = len(pre), len(pre) + len(mid)

        layers = model.model.layers
        acts, writes = [None] * len(layers), [None] * len(layers)

        def hook(l):
            def fn(module, inputs, output):
                acts[l] = inputs[0][0, a:b].float()  # (T, 2560) neuron activations
                writes[l] = output[0, a:b].float().norm(dim=-1)  # (T,)
            return fn

        handles = [layer.mlp.down_proj.register_forward_hook(hook(l)) for l, layer in enumerate(layers)]
        try:
            with torch.no_grad():
                model(ids)
        finally:
            for h in handles:
                h.remove()

        A = torch.stack(acts)  # (L, T, N)
        L, T, N = A.shape
        layer_token = torch.stack(writes).numpy()  # (L, T)
        # Compare neurons across layers in units of their layer's typical activation size (late layers run
        # >10x larger), and ignore whitespace-only tokens, where a few "massive activation" neurons always spike.
        A = A / A.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        flat = A.permute(1, 0, 2).reshape(T, L * N).clone()  # (T, L*N)
        blank = torch.tensor([not tok.decode([i]).strip() for i in mid])
        flat[blank] = float("-inf")

        # Candidate neurons: the strongest few at each token; the running panel ranks within them.
        cand = torch.unique(flat.topk(min(CANDIDATES_PER_TOKEN, L * N), dim=1).indices.flatten())
        cvals = flat[:, cand]  # (T, C)
        cummax, argcum = torch.cummax(cvals, dim=0)
        labels = [_token_label(tok, i) for i in mid]

        running = []
        for t in range(T):
            top = cummax[t].topk(min(5, cand.numel()))
            running.append([
                {"layer": int(cand[j]) // N, "neuron": int(cand[j]) % N, "value": float(v),
                 "token": labels[int(argcum[t, j])]}
                for v, j in zip(top.values.tolist(), top.indices.tolist()) if v != float("-inf")
            ])

        peak = cvals.max(dim=0)
        order = peak.values.argsort(descending=True)[:10]
        neurons = []
        for j in order.tolist():
            col = cvals[:, j]
            top3 = col.topk(min(3, T)).indices.tolist()
            neurons.append({
                "layer": int(cand[j]) // N, "neuron": int(cand[j]) % N, "peak": float(peak.values[j]),
                "token": labels[int(peak.indices[j])], "top_tokens": [labels[i] for i in top3],
            })
        return {
            "model": MODEL_ID, "prompt": prompt, "tokens": labels, "n_layers": L, "n_neurons": N,
            "layer_token": layer_token.tolist(), "neurons": neurons, "running": running,
        }
