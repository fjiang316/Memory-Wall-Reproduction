"""E1: reproduce Figure 3 of "AI and Memory Wall" -- latency of BERT-Base,
BERT-Large and GPT-2 at batch size 1 across sequence lengths, on the CPU.

  * BERT: one forward pass over L tokens.
  * GPT-2: generate L tokens one at a time from a 1-token prompt, with the KV
    cache on (greedy decoding, never stops early). Includes the LM head.
  * Precision: fp32, and int8 = PyTorch dynamic quantization of every Linear layer
    (8-bit weights; activations quantized to 8 bits on the fly), the closest
    simple match to the paper's "8-bit parameters and activations".

Usage (inside the venv, from the repo root):
    python bench/e1_fig3.py                         # full run -> results/e1_latency.csv
    python bench/e1_fig3.py --quick                 # smoke test, small lengths
    python bench/e1_fig3.py --check-flops           # compare analytic FLOPs to PyTorch's counter
    python bench/e1_fig3.py --random-init           # no download: random weights, same shapes

Latency does not depend on the weight values, so --random-init gives the same
timings as the pretrained models; use pretrained for the report if you can.
"""
import argparse
import csv
import os
import platform
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from counts import totals  # noqa: E402

# Library deprecation notices (quantize_dynamic, past_key_values naming) are not
# relevant to the measurement; keep the console readable.
warnings.filterwarnings("ignore")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

HF_NAMES = {
    "bert-base": "google-bert/bert-base-uncased",
    "bert-large": "google-bert/bert-large-uncased",
    "gpt2": "openai-community/gpt2",
}


def own_memory(model: nn.Module) -> nn.Module:
    """transformers keeps pretrained weights as views of the memory-mapped safetensors
    file. On the M1 (macOS 14, torch 2.14) FP32 GEMMs on those views die with SIGBUS,
    so copy every tensor into ordinary process memory once, before timing."""
    for mod in model.modules():
        for k, t in list(mod._parameters.items()):
            if t is not None:
                mod._parameters[k] = nn.Parameter(t.detach().clone(), requires_grad=False)
        for k, t in list(mod._buffers.items()):
            if t is not None:
                mod._buffers[k] = t.clone()
    return model


def load_model(name: str, random_init: bool):
    m, src = _load_model(name, random_init)
    return (m if random_init else own_memory(m)), src


def _load_model(name: str, random_init: bool):
    from transformers import BertConfig, BertModel, GPT2Config, GPT2LMHeadModel

    if name.startswith("bert"):
        if random_init:
            cfg = BertConfig() if name == "bert-base" else BertConfig(
                hidden_size=1024, num_hidden_layers=24, num_attention_heads=16,
                intermediate_size=4096)
            return BertModel(cfg), "random-init"
        return BertModel.from_pretrained(HF_NAMES[name]), HF_NAMES[name]
    if random_init:
        return GPT2LMHeadModel(GPT2Config()), "random-init"
    return GPT2LMHeadModel.from_pretrained(HF_NAMES[name]), HF_NAMES[name]


def conv1d_to_linear(model: nn.Module) -> nn.Module:
    """GPT-2 uses transformers' Conv1D (a transposed Linear). Dynamic quantization
    only handles nn.Linear, so swap them first (same math, weight transposed)."""
    from transformers.pytorch_utils import Conv1D

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Conv1D):
                in_f, out_f = child.weight.shape
                lin = nn.Linear(in_f, out_f)
                lin.weight.data = child.weight.data.t().contiguous()
                lin.bias.data = child.bias.data
                setattr(parent, child_name, lin)
    return model


def to_int8(model: nn.Module) -> nn.Module:
    # x86 uses fbgemm (default); ARM (e.g. Apple Silicon) needs qnnpack.
    engines = torch.backends.quantized.supported_engines
    if platform.machine().lower() in ("arm64", "aarch64") and "qnnpack" in engines:
        torch.backends.quantized.engine = "qnnpack"
    model = conv1d_to_linear(model)
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


@torch.inference_mode()
def run_bert(model, L: int):
    ids = torch.randint(1000, 20000, (1, L))
    mask = torch.ones(1, L, dtype=torch.long)
    model(input_ids=ids, attention_mask=mask)


@torch.inference_mode()
def run_gpt2(model, L: int):
    ids = torch.tensor([[464]])  # "The"
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1:].argmax(-1)
    for _ in range(L - 1):
        out = model(input_ids=nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:].argmax(-1)


def time_runs(fn, trials: int) -> list[float]:
    fn()  # warm-up (allocations, quantization scales, caches)
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return times


def check_flops(random_init: bool):
    """Compare our analytic FLOPs with torch.utils.flop_counter for L=128."""
    from torch.utils.flop_counter import FlopCounterMode

    L = 128
    for name in ("bert-base", "gpt2"):
        model, _ = load_model(name, random_init)
        model.eval()
        counter = FlopCounterMode(display=False)
        with counter:
            if name == "gpt2":
                # one full pass over L tokens has the same FLOPs as L cached steps
                with torch.inference_mode():
                    model.transformer(input_ids=torch.randint(0, 50000, (1, L)))
            else:
                run_bert(model, L)
        measured = counter.get_total_flops() / 1e9
        ours = totals(name, L)["GFLOPs"]
        print(f"{name:10s} L={L}: PyTorch counter {measured:7.2f} GFLOPs | ours {ours:7.2f} GFLOPs "
              f"| diff {100 * (ours - measured) / measured:+.1f}%")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["bert-base", "bert-large", "gpt2"])
    p.add_argument("--lengths", nargs="+", type=int, default=[128, 256, 512, 1024])
    p.add_argument("--precisions", nargs="+", default=["int8", "fp32"])
    p.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    p.add_argument("--trials", type=int, default=5)
    p.add_argument("--random-init", action="store_true")
    p.add_argument("--quick", action="store_true", help="L=32,64, 2 trials (smoke test)")
    p.add_argument("--check-flops", action="store_true")
    p.add_argument("--out", default=str(ROOT / "results" / "e1_latency.csv"))
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.check_flops:
        check_flops(args.random_init)
        return
    if args.quick:
        args.lengths, args.trials = [32, 64], 2

    threads = torch.get_num_threads()
    print(f"torch {torch.__version__}, threads={threads}, {platform.processor() or platform.machine()}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["model", "precision", "L", "threads", "median_s", "min_s", "max_s",
                        "trials", "weights", "torch"])
        for name in args.models:
            for prec in args.precisions:
                model, source = load_model(name, args.random_init)
                model.eval()
                if prec == "int8":
                    model = to_int8(model)
                for L in args.lengths:
                    if name.startswith("bert") and L > 512:
                        continue  # BERT's position embeddings stop at 512
                    fn = (lambda m=model, n=L: run_bert(m, n)) if name.startswith("bert") \
                        else (lambda m=model, n=L: run_gpt2(m, n))
                    ts = time_runs(fn, args.trials)
                    med = statistics.median(ts)
                    w.writerow([name, prec, L, threads, f"{med:.5f}", f"{min(ts):.5f}",
                                f"{max(ts):.5f}", args.trials, source, torch.__version__])
                    fh.flush()
                    print(f"{name:10s} {prec:5s} L={L:5d}  median {med * 1000:9.1f} ms")
                del model


if __name__ == "__main__":
    main()
