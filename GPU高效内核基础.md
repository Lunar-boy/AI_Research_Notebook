 A GPU  is a specialized processor designed to efficiently handle large-scale parallel computation task, such as matrix multiplications in neural networks. These tasks are divided into small programs called kernels, that are executed on GPUs. 

在最底层，GPU 运行多个线程Threads，并行操作小型但速度很快的寄存器内存register memory。在软件层面，通常多个线程（例如 32 个）被分组为线程束 (Warp)。多个线程束又被分组为线程块 (Thread Block)，which together execute a kernel on a physical core, called streaming multiprocessor (SM). 同一线程块内的线程束或线程可以通过特殊的片上共享内存 (SRAM) 进行数据通信。

When executing a kernel, a grid (with typically 3 dimensions) of Thread blocks that run in parallel is launched on the GPU. All Thread blocks have access to the large but slow off-chip high-bandwidth memory (HBM), which has both the largest latency and least bandwidth of all GPU memories. For efficient kernels it is important to minimize memory read and writes from and to HBM.

**Modern GPUs have specialized compute units – called tensor cores – that accelerate matrix multiplications on GPUs. Tensor cores have most of the GPU compute and are accessed at the warp or block level. For efficient kernels it is important to maximize tensor core utilization.**

# Triton Language

Triton 是一种 GPU 内核编程语言，并附带一个编译器，它提供了一个基于 Python 的 GPU 编程环境。用户可以通过 ` tl.load`指令从 HBM 加载数据，并通过` tl.store` 指令将数据存储到 HBM。`tl.dot`指令利用张量核心进行矩阵乘法运算。虽然 Triton 接口提高了编写高速自定义内核的效率，但有时只有使用 CUDA 内核才能达到最佳性能。与 NVIDIA 的 CUDA 编程模型（该模型允许访问 GPU 层次结构的所有级别）不同，Triton 程序在线程块级别运行，并对用户隐藏了寄存器和线程管理。
