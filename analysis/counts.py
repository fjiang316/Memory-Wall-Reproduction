"""Analytic FLOP and memory-traffic (MOP) counts for the E1 reproduction.

Follows the paper's Figure 3 conventions as far as they are stated:
  * batch size 1;
  * encoder (BERT): one forward pass over L tokens;
  * decoder (GPT-2): totals over generating the full sequence of L tokens one at a
    time, starting from a 1-token prompt, WITH a KV cache (each step processes 1
    new token and attends to all previous ones);
  * "MOPs" = bytes moved to/from memory. With the paper's 8-bit weights and
    activations, bytes == number of elements.

What is counted per transformer layer (n = new tokens this step, c = tokens attended):
  FLOPs: QKV projection, Q.K^T, softmax(.)V, output projection, 2-layer FFN
         (2 FLOPs per multiply-add; softmax/LayerNorm/GELU are ignored, < 1%).
  Bytes: every weight matrix read once per step, plus activations read/written by
         each operation (inputs, outputs, attention scores, K/V cache reads/writes).
         This is a "no reuse across operations" model: it assumes nothing stays in
         cache between operations, which is the standard roofline assumption.

The GPT-2 output layer (LM head, 50257 x 768) is excluded by default: with it,
GPT-2 does ~45% more FLOPs than BERT-Base, but the paper says the two have
"largely the same" end-to-end FLOPs, which only holds without it. Use
include_lm_head=True to see its effect (our measured latency always includes it,
because generating text needs it -- discuss this in the report).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelCfg:
    name: str
    kind: str  # "encoder" | "decoder"
    layers: int
    d: int  # hidden size
    ffn: int  # FFN inner size
    heads: int
    vocab: int


MODELS = {
    "bert-base": ModelCfg("BERT-Base", "encoder", 12, 768, 3072, 12, 30522),
    "bert-large": ModelCfg("BERT-Large", "encoder", 24, 1024, 4096, 16, 30522),
    "gpt2": ModelCfg("GPT-2", "decoder", 12, 768, 3072, 12, 50257),
}


def layer_cost(cfg: ModelCfg, n: int, c: int, bw: float, ba: float) -> tuple[float, float]:
    """FLOPs and bytes for one layer processing n new tokens against c keys.

    bw = bytes per weight, ba = bytes per activation element.
    """
    d, f, h = cfg.d, cfg.ffn, cfg.heads
    flops = (
        2 * n * d * 3 * d  # QKV projection
        + 2 * n * c * d  # Q . K^T (all heads together)
        + 2 * n * c * d  # softmax(scores) . V
        + 2 * n * d * d  # output projection
        + 2 * n * d * f * 2  # FFN up + down
    )
    weight_bytes = (3 * d * d + d * d + 2 * d * f) * bw
    act_elems = (
        n * d + 3 * n * d  # QKV: read input, write Q,K,V
        + 2 * n * d  # append new K,V to the cache (decoder) / store K,V (encoder)
        + 2 * c * d  # read all K and V
        + 4 * n * c * h  # scores: write, softmax read+write, read for .V
        + n * d  # attention output
        + 2 * n * d  # output projection in/out
        + n * d + 2 * n * f + n * d  # FFN: input, hidden write+read, output
    )
    return flops, weight_bytes + act_elems * ba


def lm_head_cost(cfg: ModelCfg, n: int, bw: float, ba: float) -> tuple[float, float]:
    return 2 * n * cfg.d * cfg.vocab, cfg.d * cfg.vocab * bw + (n * cfg.d + n * cfg.vocab) * ba


def totals(model: str, L: int, bw: float = 1.0, ba: float = 1.0,
           include_lm_head: bool = False) -> dict:
    """Total FLOPs, bytes and arithmetic intensity for one inference of length L."""
    cfg = MODELS[model]
    flops = byts = 0.0
    if cfg.kind == "encoder":
        f, b = layer_cost(cfg, L, L, bw, ba)
        flops, byts = f * cfg.layers, b * cfg.layers
    else:
        for t in range(1, L + 1):  # step t: 1 new token, attends to t tokens
            f, b = layer_cost(cfg, 1, t, bw, ba)
            flops += f * cfg.layers
            byts += b * cfg.layers
            if include_lm_head:
                fh, bh = lm_head_cost(cfg, 1, bw, ba)
                flops += fh
                byts += bh
    return {
        "model": model,
        "L": L,
        "GFLOPs": flops / 1e9,
        "MOPs_GB": byts / 1e9,
        "arith_intensity": flops / byts,
    }


if __name__ == "__main__":
    print(f"{'model':11s} {'L':>5s} {'GFLOPs':>9s} {'MOPs (GB)':>10s} {'FLOP/byte':>10s}")
    for m in MODELS:
        for L in (128, 256, 512, 1024):
            if MODELS[m].kind == "encoder" and L > 512:
                continue
            r = totals(m, L)
            print(f"{m:11s} {L:5d} {r['GFLOPs']:9.1f} {r['MOPs_GB']:10.3f} {r['arith_intensity']:10.1f}")
