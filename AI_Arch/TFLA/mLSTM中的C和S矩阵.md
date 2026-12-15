在 mLSTM 的分块并行（Chunkwise Parallel）算法中，同时存在 $\boldsymbol{C}$（形如 $\boldsymbol{K}^\top \boldsymbol{V}$）和 $\boldsymbol{S}$（形如 $\boldsymbol{Q}\boldsymbol{K}^\top$），本质上是**矩阵乘法结合律（Associativity）在不同计算边界下的最优选择**——即在“跨块长程记忆”与“块内局部并行”之间做出的硬件级（Tensor Core）与复杂度权衡。

  
对于一个因果序列的注意力/记忆读取，第 $t$ 步的输出本质上是：

$$\boldsymbol{h}_t = \sum_{j \le t} w_{t,j} (\boldsymbol{q}_t^\top \boldsymbol{k}_j) \boldsymbol{v}_j^\top$$

根据矩阵乘法的结合律，这里有两种完全等价的计算顺序：

- **注意力形式（先算 $\boldsymbol{Q}\boldsymbol{K}^\top$，即 $\boldsymbol{S}$）**：$(\boldsymbol{Q}\boldsymbol{K}^\top)\boldsymbol{V}$。显式构造 $L \times L$ 的注意力权重矩阵 $\boldsymbol{S}$，再乘以 $\boldsymbol{V}$。
- **递归/状态形式（先算 $\boldsymbol{K}^\top\boldsymbol{V}$，即 $\boldsymbol{C}$）**：$\boldsymbol{Q}(\boldsymbol{K}^\top\boldsymbol{V})$。先把历史的所有 $\boldsymbol{k}_j \boldsymbol{v}_j^\top$ 外积压缩成一个固定大小（$d_k \times d_v$）的状态矩阵 $\boldsymbol{C}$，再用 $\boldsymbol{Q}$ 去左乘它。

# 如果全程只用 $\boldsymbol{C}$ 的递推方式（类似传统 RNN 逐步更新 $\boldsymbol{C}_t = f_t \boldsymbol{C}_{t-1} + i_t \boldsymbol{k}_t \boldsymbol{v}_t^\top$）：

- 在长度为 $C$ 的**当前块内部**，每个 token $t \in [1, C]$ 看到的 $\boldsymbol{C}_t$ 都不一样（第 1 个 token 只能看到第 1 个 KV，第 2 个 token 看到前 2 个 KV……）。
- 如果强行用 $\boldsymbol{C}$ 计算块内部分，就必须**在硬件上实例化并读写 $C$ 个独立的 $d_k \times d_v$ 状态矩阵**（显存爆炸，且无法利用矩阵乘法单元 Tensor Core 并行）。
- 相反，改用 $\boldsymbol{S} = (\boldsymbol{Q}^{(k)}{\boldsymbol{K}^{(k)}}^\top) \odot \text{CausalMask}$，只需要在块内做一次 $C \times C$ 的稠密矩阵乘法（$C$ 通常取 $64$ 或 $128$，极小，直接放进 GPU SRAM/寄存器），就能**一次性并行算出块内所有位置的因果输出**。


# 如果全程只用 $\boldsymbol{S}$ 的形式（类似标准 Transformer Attention）：

  

- 序列总长 $T$ 很大时（如 $T = 32\text{k}$），全局的 $\boldsymbol{S}$ 矩阵大小为 $T \times T$，计算和显存复杂度退化为 $O(T^2)$，失去了线性注意力 / RNN 的 $O(T)$ 优势。
- 而把第 $1 \sim k-1$ 块的历史信息压缩进 $\boldsymbol{C}_{k-1}$（维度仅为 $d_k \times d_v$，与序列长度 $T$ 无关），当前块只需要做一次 $\boldsymbol{Q}^{(k)} \boldsymbol{C}_{k-1}$ 矩阵乘法，就能瞬间读取全部历史记忆，将跨块复杂度锁定在 $O(T)$。

| **矩阵**                     | **计算形式**                                                        | **覆盖范围**                                                         | **为什么用它？**                                                          |
| -------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------- |
| **$\boldsymbol{C}_{k-1}$** | $\sum \boldsymbol{k}_j \boldsymbol{v}_j^\top$（$d_k \times d_v$） | **块间（Inter-chunk）**<br><br>  <br>  <br><br>第 $1 \sim k-1$ 块的所有历史 | 维度与序列长度无关，避免 $O(T^2)$ 复杂度，实现长序列线性扩展与 $O(1)$ 推理显存。                   |
| **$\boldsymbol{S}^{(k)}$** | $\boldsymbol{Q}^{(k)}{\boldsymbol{K}^{(k)}}^\top$（$C \times C$） | **块内（Intra-chunk）**<br><br>  <br>  <br><br>当前第 $k$ 块的局部窗口        | 块大小 $C$ 固定且较小，可直接通过下三角掩码并行计算，避免块内逐步递推 $\boldsymbol{C}_t$ 导致的硬件串行瓶颈。 |

**$\boldsymbol{C}$ 负责以 $O(1)$ 空间压缩无限长的“过去”，$\boldsymbol{S}$ 负责在固定大小的“现在”窗口内榨干 GPU Tensor Core 的并行算力。**（这与 Mamba-2 中的 SSD / 结构化状态空间对偶理论是完全一致的数学本质。）