"""One fresh process per arm, with identical inputs and initial operators."""

import argparse
import json
import statistics
import time

import torch

from torchcst import BalancedArcAdam, CSTLinear, chart_presets, kernels


def run(mode):
    import triton

    torch.manual_seed(9003)
    torch.backends.cuda.matmul.allow_tf32 = False
    grid = chart_presets.regular_grid(128)
    layer = CSTLinear(grid, grid, atoms=896, kernel=kernels.balanced_arc())
    if mode == "dense":
        model = torch.nn.Linear(128, 128, bias=False)
        with torch.no_grad():
            model.weight.copy_(layer.dense_weight())
    else:
        model = layer
    model.cuda()
    data = torch.Generator().manual_seed(234)
    x = torch.randn(64, 128, generator=data).cuda().requires_grad_()
    target = torch.randn(64, 128, generator=data).cuda()
    if mode in ("dense", "adam"):
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
    else:
        opt = BalancedArcAdam(model, lr=0.01, cooperation=mode, check_finite=False)

    def step():
        opt.zero_grad(set_to_none=True)
        x.grad = None
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        opt.step()
        return loss.detach()

    initial = float(step())
    for _ in range(9):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    windows = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(10):
            loss = step()
        torch.cuda.synchronize()
        windows.append((time.perf_counter() - start) * 100)
    allocated = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    if not all(
        torch.isfinite(t).all()
        for t in (
            loss,
            x.grad,
            *model.parameters(),
            *(p.grad for p in model.parameters()),
        )
    ):
        raise FloatingPointError(mode)
    return dict(
        mode=mode,
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=triton.__version__,
        first_mse=initial,
        last_mse=float(loss),
        ms=statistics.median(windows),
        windows_ms=windows,
        peak_allocated=allocated,
        peak_reserved=reserved,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["dense", "adam", "none", "smooth", "pair"])
    print(json.dumps(run(parser.parse_args().mode), allow_nan=False))
