在 **TFLA (Tiled Flash Linear Attention)** 的 GPU kernel中，**所有按块（Chunk）和按子块（Tile）拆开的局部计算，全都在 SRAM（片上共享内存/寄存器）里完成**；只有极少数跨块的中间状态（State）才会写回 HBM。TFLA 把**最吃显存带宽的中间矩阵**（如门控矩阵 $D^{(k)}$、局部注意力得分矩阵 $Q^{(k)} (K^{(k)})^\top$、以及它们和 $V^{(k)}$ 相乘前的权重矩阵）全部锁死在了 **SRAM / 寄存器** 里；HBM 里只流转原始输入 $(Q, K, V, \text{gates})$、最终输出 $H$、以及每块一个的固定大小隐状态。

# 阶段一：循环更新隐状态（Recurrent Kernel / State Passing）

这一步的目的是算出每个块开头对应的历史隐状态 $C_{k-1}$ 和归一化向量 $n_{k-1}$。

- **从 HBM 读入 SRAM**：按顺序读取当前块（第 $k$ 块）的 $K^{(k)}$、$V^{(k)}$ 以及门控向量（遗忘门 $f$ 和输入门 $i$）。
- **在 SRAM 里计算**：
    
    1. 在 SRAM 中计算该块的累积遗忘门（cumsum）和块内衰减系数。
    2. 在 SRAM 中将 $K^{(k)}$ 和衰减权重相乘，得到带权重的 $\tilde{K}^{(k)}$。
    3. **核心更新**：在 SRAM（Tensor Core）里做一次矩阵乘法 $(\tilde{K}^{(k)})^\top V^{(k)}$，并加上衰减后的上一个状态 $\text{decay} \cdot C_{k-1}$，得到新的状态 $C_k$。
    4. 同步更新归一化状态 $n_k$ 和缩放因子 $m_k$。
    
- **写回 HBM**：只把更新后的小矩阵 $C_k$（形状 $d_{qk} \times d_v$）和向量 $n_k$ 写回 HBM。_(注意：$K^{(k)}$ 和 $V^{(k)}$ 算完这步就不再写回任何新东西了)_。


# 阶段二：并行计算最终输出（Parallel Output Kernel）

拿到所有块的起始状态 $C_0, C_1, \dots, C_{N-1}$ 后，这一步就可以在所有块 $k = 1 \dots N$ 上**完全并行**地跑，每个 Thread Block（Streaming Multiprocessor）负责一个块。

  

对于第 $k$ 个块，**以下所有计算全部在同一个 Kernel 的 SRAM 里一气呵成，中间结果绝不落盘到 HBM**：

1. **块间贡献（Inter-chunk）**：
    
    - 从 HBM 读入 $Q^{(k)}$、状态矩阵 $C_{k-1}$、$n_{k-1}$。
    - 在 SRAM 中给 $Q^{(k)}$ 乘上从块开头到位置 $t$ 的累积衰减因子，得到 $\tilde{Q}^{(k)}$。
    - 在 SRAM 中计算 $\tilde{Q}^{(k)} C_{k-1}$（和分母 $\tilde{Q}^{(k)} n_{k-1}$），结果**暂存在寄存器/SRAM 的累加器（accumulator）中**。
2. **块内贡献（Intra-chunk）**：
    
    - 从 HBM 读入当前块的 $K^{(k)}$、$V^{(k)}$ 以及门控向量 $\mathbf{b}_k, \bar{\mathbf{i}}_k$（如果块太大，还会进一步切成更小的 Tile，比如 $B_Q \times B_{KV}$）。
    - **在 SRAM 中构造 $D^{(k)}$**：通过广播相减得到对数空间的门控矩阵 $D^{(k)}$（形状 $L_q \times L_{kv}$），并应用 Causal Mask（上三角置为 $-\infty$）。
    - **在 SRAM 中做局部点积**：计算 $S^{(k)} = Q^{(k)} (K^{(k)})^\top$，然后和 $D^{(k)}$ 做数值稳定的逐元素加权（类似 Online Softmax 的减去最大值再 `exp`），得到权重矩阵 $\tilde{S}^{(k)}$。
    - **在 SRAM 中乘 $V$**：计算 $\tilde{S}^{(k)} V^{(k)}$。
    - (**最关键的一步**)：**$D^{(k)}$、$S^{(k)}$ 和 $\tilde{S}^{(k)}$ 这几个 $C \times C$ 的矩阵，从诞生到乘完 $V^{(k)}$，全程只存在于 SRAM / 寄存器中，从来没有写回过 HBM。**
    
3. **合并与归一化**：
    
    - 在 SRAM 里直接把**块间分子**（$\tilde{Q}^{(k)} C_{k-1}$）和**块内分子**（$\tilde{S}^{(k)} V^{(k)}$）相加，再除以合并后的分母（结合块间和块内的 $m$ 值做数值稳定归一化）。
    - **写回 HBM**：只把最终的输出张量 $H^{(k)}$（形状 $C \times d_v$）写回 HBM。
        


