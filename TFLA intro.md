The success of these emerging recurrent architectures is based on two main pillars 支柱: (1) **A parallel or chunkwise-parallel formulation** , which, like Attention, calculates all outputs in parallel during training, and (2) **kernel implementations** that are close to or exceed training speeds of FlashAttention. 

"Gated linear attention transformers with hardware-efficient training." show that their **custom Flash Linear Attention (FLA) kernels**, based on the **chunkwise-parallel formulation** of linear RNNs, achieve faster runtimes than FlashAttention. 

They accomplish this by dividing the sequence into chunks and recurrently materializing only the initial RNN state of each chunk in GPU memory. 并仅在 GPU 内存中反复实例化每个数据块的初始 RNN 状态。

For a small chunk size and long sequences, this leads to a large amount of intermediate states to be stored and loaded from GPU memory, which increases memory consumption and decreases arithmetic intensity. Since modern GPUs see a faster increase in computation throughput than memory bandwidth 由于现代 GPU 计算吞吐量的增长速度快于内存带宽的增长速度 "AI and Memory Wall ."

A simple approach would be to increase the chunk size. However, the chunk size of FLA is limited by the physical SRAM available on the GPU.

To solve this problem, we introduce **Tiled Flash Linear Attention** (TFLA) which enables unlimited chunk sizes by introducing a second level of sequence parallelism via tiling of the matrix computations in sequence dimension within each chunk. 通过在每个数据块内，沿序列维度对矩阵计算进行分块（tiling），从而引入第二层序列并行。
