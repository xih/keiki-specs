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


def run(prompt: str, steps: int = 12, lr: float = 3e-3, max_new_tokens: int = 64) -> dict:
    with _lock:
        s = _load()
        torch, tok, model, original = s["torch"], s["tok"], s["model"], s["original"]
        n_layers = model.config.num_hidden_layers
        params = dict(model.named_parameters())
        targets = [[params[_name(l, m)] for l in range(n_layers)] for m in MODULES]

        # Always start from the published weights.
        with torch.no_grad():
            for row, m in zip(targets, MODULES):
                for l, p in enumerate(row):
                    p.copy_(original.get_tensor(_name(l, m)).to(p.dtype))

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
