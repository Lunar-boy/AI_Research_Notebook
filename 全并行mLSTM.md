由于RNN在训练时是逐步递推的，全并行后把整个序列一次性写成矩阵运算，同时通过一系列数学技巧解决数值稳定性（防止指数爆炸或下溢）

For the parallel formulation it is assumed that all inputs are available at once.
Then, the queries, keys and values $q_t,k_tv_t$ can be stacked into the matrices $Q, K \in R^{T \times d_{qk}}, V \in R^{T \times d_{hv}}$ in order to compute all hidden states ${H} \in R^{T \times d_{hv}}$ in parallel using the following equations:
$$
\begin{aligned}
\widetilde{\mathbf{D}} &= \log \mathbf{F} + \tilde{\mathbf{I}} \\
\mathbf{m} &= \max_j \widetilde{\mathbf{D}}_{ij} \\
\mathbf{D} &= \exp(\widetilde{\mathbf{D}} - \mathbf{m}) \\
\mathbf{S} &= \frac{1}{\sqrt{d_{qk}}} \, \mathbf{Q}\mathbf{K}^\top \\
\overline{\mathbf{S}} &= \mathbf{S} \odot \mathbf{D} \\
\mathbf{n} &= \max \left( |\overline{\mathbf{S}} \, \mathbf{1}|, \exp(-\mathbf{m}) \right) \\
\mathbf{H} &= \left(\overline{\mathbf{S}} \odot \left(\mathbf{n}^{-1}\right)\right) \mathbf{V}
\end{aligned}
$$
   where $1 \in R^{T}$ is a vector of ones. The logarithmic forget gate activation matrix $\log {F} \in R^{T \times T}$ is computed by
$$    \begin{equation}
        \log {F}_{ij} = \begin{cases}
            - \infty                                                                                                           & \text{for} \; i < j \\ 
            0                                                                                                           & \text{for} \; i = j \\ 
            \log \left(\prod_{k=j+1}^{i} \sigma\left(\tilde{f}_k\right) \right) = \sum_{k=j+1}^{i} \log \sigma\left(\tilde{f}_k\right) & \text{for} \; i > j 
        \end{cases}.
    \end{equation}$$
Similarly, the input gate pre-activation matrix $\tilde{{I}} \in R^{T \times T}$ is given by$$\begin{equation}
        \tilde{{I}}_{ij} = \begin{cases}
            0             & \text{for} \; i < j    \\ %
            \tilde{i}_j & \text{for} \; i \geq j %
        \end{cases}.
    \end{equation}$$
# 1. 门控衰减矩阵的构造

在 mLSTM 中，记忆状态是一个矩阵 $\boldsymbol{C}_t = f_t \boldsymbol{C}_{t-1} + i_t \boldsymbol{v}_t \boldsymbol{k}_t^\top$，其中 $f_t = \sigma(\tilde{\mathrm{f}}_t)$ 是遗忘门，$i_t = \exp(\tilde{\mathrm{i}}_t)$ 是指数激活的输入门。当把 $t=1 \dots T$ 展开成全并行矩阵时，第 $j$ 步写入的信息传递到第 $i$ 步（$i \ge j$）的累积权重为 $i_j \prod_{k=j+1}^i f_k$。为了防止连乘导致浮点数下溢，全部转入对数空间计算：

- **对数遗忘门矩阵 $\log \mathbf{F} \in \mathbb{R}^{T \times T}$**：
    
    - $i < j$（未来时刻）：设为 $-\infty$，取指数后为 $0$，天然实现**因果掩码（Causal Mask）**。
        
    - $i = j$（当前时刻）：设为 $0$，即 $\exp(0)=1$，刚写入的信息尚未经过遗忘。
        
    - $i > j$（过去时刻）：将连乘 $\prod_{k=j+1}^i \sigma(\tilde{\mathrm{f}}_k)$ 转化为对数累加 $\sum_{k=j+1}^i \log \sigma(\tilde{\mathrm{f}}_k)$（可用 Prefix Sum 高效并行计算）。
        
- **输入门预激活矩阵 $\tilde{\mathbf{I}} \in \mathbb{R}^{T \times T}$**：
    
    - 由于输入门采用指数激活 $i_j = \exp(\tilde{\mathrm{i}}_j)$，取对数后就是预激活值 $\tilde{\mathrm{i}}_j$ 本身（广播到下三角区域 $i \ge j$）。
- **对数衰减总矩阵 $\widetilde{\mathbf{D}}$**：
    $$\widetilde{\mathbf{D}} = \log \mathbf{F} + \tilde{\mathbf{I}}$$
    
    直接把输入强度和遗忘衰减在指数域相加，得到从 token $j$ 到 token $i$ 的原始对数权重。

# 2. 数值稳定化技巧

因为输入门 $i_j = \exp(\tilde{\mathrm{i}}_j)$ 没有上限，如果 $\tilde{\mathrm{i}}_j$ 很大，$\exp(\widetilde{\mathbf{D}})$ 极易发生 `float16/bfloat16` 溢出（Overflow）。这里借鉴了 **Safe Softmax / FlashAttention** 的平抑最大值技巧：

- 按行（对每个 query 位置 $i$）找出对数衰减矩阵的最大值 $\boldsymbol{m}_i = \max_j \widetilde{\mathbf{D}}_{ij}$。
    
- 减去最大值后再取指数 $\mathbf{D} = \exp(\widetilde{\mathbf{D}} - \boldsymbol{m})$。这样保证了 $\mathbf{D}$ 中所有元素都在 $[0, 1]$ 之间，彻底消除了指数爆炸风险（后面会在归一化项 $\boldsymbol{n}$ 中把 $\exp(-\boldsymbol{m})$ 补偿回来）。

# 3. 加权注意力计算与归一化

- **原始相似度矩阵 $\mathbf{S}$**：计算标准的缩放点积 $\mathbf{S} = \frac{1}{\sqrt{d_{qk}}} \boldsymbol{Q}\boldsymbol{K}^\top$。
    
- **门控调制后的注意力矩阵 $\overline{\mathbf{S}}$**：将相似度矩阵与门控衰减矩阵逐元素相乘$\overline{\mathbf{S}} = \mathbf{S} \odot \mathbf{D}$。
    
- **稳定归一化因子 $\boldsymbol{n} \in \mathbb{R}^T$**：$$\boldsymbol{n} = \max \left( \vert{}\overline{\mathbf{S}} \mathbf{1}\vert{}, \exp(-\boldsymbol{m}) \right)$$
    - $\vert{}\overline{\mathbf{S}} \mathbf{1}\vert{}$ 是对 $\overline{\mathbf{S}}$ 按行求和并取绝对值（因为线性注意力中 $\boldsymbol{q}_i^\top \boldsymbol{k}_j$ 可能为负，所以必须加绝对值防止正负抵消导致分母接近 $0$）。**S是T* T的矩阵，乘以 T * 1 的向量得到一个向量**
        
    - 与 $\exp(-\boldsymbol{m})$ 取最大值是一个双保险机制：一方面把前面减去的 $\boldsymbol{m}$ 缩放回来，另一方面确保当门控衰减很小（$\boldsymbol{m}$ 很大）时分母至少为 $1$（未缩放前），防止分母过小引发梯度爆炸。
- **最终输出 $\mathbf{H}$**：用归一化因子逐行缩放注意力权重后，乘以 Value 矩阵 $\boldsymbol{V}$，得到所有时间步的隐藏状态输出。公式里的**带广播的哈达玛积**，作者借用了pytorch的广播把n向量扩展为矩阵，纯线性代数符号等价于左乘对角矩阵$diag(n)^{-1}\overline{S}$
