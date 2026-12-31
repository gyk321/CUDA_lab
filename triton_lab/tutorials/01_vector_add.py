import torch

import triton
import triton.language as tl
import os
os.makedirs("triton_lab/tutorials/plots/01_vector_add", exist_ok=True)

DEVICE = triton.runtime.driver.active.get_active_torch_device()
# DEVICE = torch.device(f"cuda:{torch.cuda.current_device()}")
@triton.jit
def add_kernel(x_ptr,y_ptr,output_ptr,n_elements,BLOCK_SIZE:tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets,mask=mask)
    y = tl.load(y_ptr + offsets,mask=mask)
    output = x + y
    tl.store(output_ptr + offsets,output,mask=mask)

def add(x:torch.Tensor,y:torch.Tensor):
    output = torch.empty_like(x)
    assert x.device == DEVICE and y.device == DEVICE and output.device == DEVICE, "All tensors must be on the same device"
    n_elements = x.numel()      # 获取张量中的元素总数。
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    add_kernel[grid](x,y,output,n_elements,BLOCK_SIZE=1024)
    return output

torch.manual_seed(0)
size = 98432
x = torch.randn(size,device=DEVICE)
y = torch.randn(size,device=DEVICE)
output_torch = x + y
output_triton = add(x,y)
print(output_torch)
print(output_triton)

print(f'The maximum difference between torch and triton outputs is: 'f'{torch.max(torch.abs(output_torch - output_triton))}')

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['size'],  # argument names to use as an x-axis for the plot
        x_vals=[2**i for i in range(12, 28, 1)],  # argument values to use as an x-axis for the plot
        x_log = True,  # whether to plot the x-axis in a logarithmic scale
        line_arg='provider',  # argument name whose value corresponds to a different line in the plot
        line_vals=['triton', 'torch'],  # argument values corresponding to different lines
        line_names=['Triton', 'Torch'],  # label names for the lines
        styles=[('blue', '-'), ('green', '-')],  # line styles for the lines
        ylabel="GB/s",  # label name for the y-axis
        plot_name="vector_add_performance",  # name for the plot
        args={},
    )
)
def benchmark(size, provider):
    x = torch.randn(size, device=DEVICE,dtype=torch.float32)
    y = torch.randn(size, device=DEVICE,dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch':
        ms,min_ms,max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)
    if provider == 'triton':
        ms,min_ms,max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)
    gbps = lambda ms: 3 * x.numel() * x.element_size() / ms / 1e6
    return gbps(ms), gbps(min_ms), gbps(max_ms)

benchmark.run(print_data=True, show_plots=False,save_path="triton_lab/tutorials/plots/01_vector_add")