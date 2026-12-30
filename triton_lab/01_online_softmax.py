import argparse
import torch
import triton
import triton.language as tl


@triton.jit
def softmax_online_2pass_kernel(
    x_ptr, y_ptr,
    stride_x_row, stride_y_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_x_ptr = x_ptr + row_idx * stride_x_row
    row_y_ptr = y_ptr + row_idx * stride_y_row

    # TODO (Pass 1): 初始化标量 m = -inf, d = 0.0 (float32)
    # 沿列循环 col_start in tl.range(0, n_cols, BLOCK_SIZE):
    #   1. 计算 offsets = col_start + tl.arange(0, BLOCK_SIZE) 与 mask = offsets < n_cols
    #   2. 加载当前分块 x = tl.load(row_x_ptr + offsets, mask=mask, other=-float("inf"))
    #   3. 求块内最大值 m_ij = tl.max(x, axis=0)
    #   4. 按 Online Softmax 递推更新 m_new 与 d（复用你在 CUDA v1 写过的完全相同公式）
    #
    # TODO (Pass 2): 再循环一次 col_start in tl.range(0, n_cols, BLOCK_SIZE):
    #   1. 重新加载 x
    #   2. 计算 y = tl.exp(x - m) / d
    #   3. tl.store(row_y_ptr + offsets, y, mask=mask)
    pass


@triton.jit
def softmax_1pass_row_kernel(
    x_ptr, y_ptr,
    stride_x_row, stride_y_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_x_ptr = x_ptr + row_idx * stride_x_row
    row_y_ptr = y_ptr + row_idx * stride_y_row

    # TODO (1-pass 整行塞寄存器):
    #   1. offsets = tl.arange(0, BLOCK_SIZE), mask = offsets < n_cols
    #   2. 一次性 tl.load 整行到 x（other=-float("inf")）
    #   3. x_minus_max = x - tl.max(x, axis=0)
    #   4. num = tl.exp(x_minus_max)
    #   5. den = tl.sum(num, axis=0)
    #   6. tl.store(row_y_ptr + offsets, num / den, mask=mask)
    pass


def run_triton_softmax(x: torch.Tensor, mode: str, block_size: int, num_warps: int):
    M, N = x.shape
    y = torch.empty_like(x)
    grid = (M,)
    if mode == "online":
        compiled = softmax_online_2pass_kernel[grid](
            x, y, x.stride(0), y.stride(0), N,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
    else:
        assert block_size >= N, "row1pass 模式要求 BLOCK_SIZE >= N"
        compiled = softmax_1pass_row_kernel[grid](
            x, y, x.stride(0), y.stride(0), N,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
    return y, compiled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["online", "row1pass"], default="online")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--num-warps", type=int, default=8)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    M, N = 4096, 16384
    torch.manual_seed(42)
    x = torch.empty((M, N), device="cuda", dtype=torch.float32).uniform_(-5.0, 5.0)

    if args.profile:
        # 仅单次发射，供 ncu 快速捕获
        run_triton_softmax(x, args.mode, args.block_size, args.num_warps)
        torch.cuda.synchronize()
        return

    # 1. 首次调用（触发 JIT 编译）并打印编译器元数据
    y, compiled = run_triton_softmax(x, args.mode, args.block_size, args.num_warps)
    torch.cuda.synchronize()

    n_regs = getattr(compiled, "n_regs", "N/A")
    n_spills = getattr(compiled, "n_spills", "N/A")
    smem = getattr(getattr(compiled, "metadata", None), "shared", "N/A")
    print(f"[Compiler Meta] mode={args.mode}, BLOCK={args.block_size}, warps={args.num_warps} "
          f"| n_regs={n_regs}, n_spills={n_spills}, smem={smem} B")

    # 2. 对拍 FP64 参考值（对齐 CUDA 精度标准）
    ref = torch.softmax(x.double(), dim=-1).float()
    max_abs_err = (y - ref).abs().max().item()
    max_row_sum_err = (y.sum(dim=-1) - 1.0).abs().max().item()
    status = "PASS" if (max_abs_err < 1e-6 and max_row_sum_err < 1e-5) else "FAIL"
    print(f"[{status}] max_abs_err={max_abs_err:.3e}, max_row_sum_err={max_row_sum_err:.3e}")

    # 3. Warmup + CUDA Event 计时（同口径对比 2.057 ms）
    for _ in range(10):
        run_triton_softmax(x, args.mode, args.block_size, args.num_warps)
    torch.cuda.synchronize()

    iters = 50
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run_triton_softmax(x, args.mode, args.block_size, args.num_warps)
    end.record()
    torch.cuda.synchronize()

    ms = start.elapsed_time(end) / iters
    eff_bw = (2 * M * N * 4) / (ms * 1e-3) / 1e9  # 1 读 + 1 写算法有效带宽
    print(f"triton_{args.mode} (B={args.block_size}, W={args.num_warps}): "
          f"{ms:.3f} ms | Eff BW: {eff_bw:.1f} GB/s")


if __name__ == "__main__":
    main()