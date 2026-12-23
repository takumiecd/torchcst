"""CUDA graph replay and full-step timing for the public Split Fourier Q/K API."""

import gc
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from torchcst import CSTLinear, SplitFourierAdam, chart_presets, kernels


def build(n, mode):
    torch.manual_seed(137 + n)
    g = chart_presets.regular_grid(n)
    model = nn.ModuleList(
        CSTLinear(g, g, atoms=7 * n, kernel=kernels.split_fourier(), device="cuda")
        for _ in range(2)
    )
    if mode == "dense":
        with torch.no_grad():
            for i, layer in enumerate(model):
                dense = nn.Linear(n, n, bias=False, device="cuda")
                dense.weight.copy_(layer.dense_weight())
                model[i] = dense
    if mode in ("current", "power"):
        opt = SplitFourierAdam(
            [tuple(model)], direction=mode, capturable=True, fused=True
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=0.01, capturable=True, fused=True)
    return model, opt


def read_state(model, opt):
    return [
        v.detach().clone()
        for p in model.parameters()
        for v in (p, *opt.state[p].values())
    ]


def run(n, mode, *, check):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model, opt = build(n, mode)
    # Same inputs and targets for all arms, independent of initialization draws.
    torch.manual_seed(427 + n)
    x = torch.randn(24, 64, n, device="cuda", requires_grad=True)
    y = torch.randint(64, (24, 4, 64), device="cuda")

    def update():
        opt.zero_grad(set_to_none=True)
        x.grad = None
        q, k = [op(x).view(24, 64, 4, n // 4).transpose(1, 2) for op in model]
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(n // 4)
        loss = F.cross_entropy(logits.flatten(0, 2), y.flatten())
        loss.backward()
        opt.step()
        return loss

    for _ in range(5):
        update()
    if check:
        before = read_state(model, opt)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss = update()
    if check:
        for _ in range(4):
            graph.replay()
        actual = read_state(model, opt) + [x.grad.clone(), loss.clone()]
        with torch.no_grad():
            live = [v for p in model.parameters() for v in (p, *opt.state[p].values())]
            for v, b in zip(live, before, strict=True):
                v.copy_(b)
        for _ in range(4):
            eager = update()
        expected = read_state(model, opt) + [x.grad, eager]
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            assert a.isfinite().all()
        return
    for _ in range(12):
        graph.replay()
    loops = 100
    begin, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    begin.record()
    for _ in range(loops):
        graph.replay()
    end.record()
    end.synchronize()
    assert loss.isfinite() and all(
        int(opt.state[p]["step"]) == 5 + 12 + loops for p in model.parameters()
    )
    print(
        json.dumps(
            {
                "width": n,
                "mode": mode,
                "checked": True,
                "steps": loops,
                "ms": begin.elapsed_time(end) / loops,
                "allocated": torch.cuda.max_memory_allocated(),
                "reserved": torch.cuda.max_memory_reserved(),
                "loss": float(loss),
            }
        ),
        flush=True,
    )


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            }
        ),
        flush=True,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for n in (64, 128, 256):
            for mode in ("dense", "plain", "power", "current"):
                run(n, mode, check=True)
                run(n, mode, check=False)
        stream.synchronize()
    print(json.dumps({"done": True}), flush=True)


if __name__ == "__main__":
    main()
