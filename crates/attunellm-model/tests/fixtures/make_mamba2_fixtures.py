"""Mamba 2 references (Mamba-Codestral): a tiny random one made and run by
Hugging Face transformers (CPU, float32).

  tiny_mamba2/   3 layers, each a mixer alone: 8 heads of 8 values with 16
                 states a value, in 2 groups, after a causal convolution of 4
                 taps; its config.json has an `Infinity`, as the published one
  tiny_mamba2_ref.safetensors / .json   every position's logits for three
                 prompts, and 12 greedy tokens each

    python make_mamba2_fixtures.py   (torch, transformers 5)
"""

import json
import pathlib
import shutil

import torch
import transformers
from safetensors.torch import save_file

HERE = pathlib.Path(__file__).parent
torch.set_grad_enabled(False)
config = transformers.Mamba2Config(
    vocab_size=96, hidden_size=32, expand=2, num_hidden_layers=3, num_heads=8, head_dim=8, state_size=16, n_groups=2,
    conv_kernel=4, layer_norm_epsilon=1e-5, tie_word_embeddings=False, bos_token_id=0, eos_token_id=0, pad_token_id=0)
model = transformers.Mamba2ForCausalLM(config)
torch.manual_seed(2)
for name, p in model.named_parameters():
    if "norm" in name:
        torch.nn.init.normal_(p, mean=1.0, std=0.2)
    elif name.endswith("A_log"):
        torch.nn.init.uniform_(p, 0.0, 2.5)
    elif name.endswith("dt_bias"):
        torch.nn.init.uniform_(p, -4.0, 0.5)  # slow and fast heads
    elif name.endswith(".D"):
        torch.nn.init.normal_(p, mean=1.0, std=0.3)
    else:
        torch.nn.init.normal_(p, std=0.3)
model = model.float().eval()
out = HERE / "tiny_mamba2"
shutil.rmtree(out, ignore_errors=True)
model.save_pretrained(out)
(out / "generation_config.json").unlink(missing_ok=True)
settings = json.loads((out / "config.json").read_text())
settings["time_step_limit"] = [0.0, float("inf")]
(out / "config.json").write_text(json.dumps(settings, indent=1))

prompts = [[2, 17, 42, 9], [2] + [(7 * i + 3) % 90 + 3 for i in range(23)], [2, 63, 30, 11, 77, 24, 58, 13, 92, 40, 5, 95]]
made, greedy = {}, []
for i, prompt in enumerate(prompts):
    def logits(ids):
        # Without a cache: the whole text every time.
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]
    made[f"logits_{i}"] = logits(prompt).contiguous()
    ids = list(prompt)
    for _ in range(12):
        ids.append(int(logits(ids)[-1].argmax()))
    greedy.append(ids[len(prompt):])
save_file(made, HERE / "tiny_mamba2_ref.safetensors")
(HERE / "tiny_mamba2_ref.json").write_text(json.dumps(
    {"versions": {m.__name__: m.__version__ for m in (torch, transformers)}, "prompts": prompts, "greedy_12": greedy},
    indent=1))
print(greedy, {k: tuple(v.shape) for k, v in model.state_dict().items() if "layers.0" in k or "layers" not in k})
