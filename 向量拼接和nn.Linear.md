**“向量拼接（Concatenation）”意思是把多个特征向量首尾相连，拼成一个更长的列向量**。

**方括号与分号 `[ ; ]`**：在矩阵论和深度学习论文中，方括号表示把里面的元素组合在一起。用**分号 `;`**（而不是逗号 `,`）是为了强调**垂直堆叠**——因为 $\mathbfit{z}_{t}$ 等默认都是竖着的列向量，用分号把它们上下接起来，拼完之后依然是一个竖着的**列向量**。

$z_t=\begin{bmatrix}z_1\\z_2\\z_3\end{bmatrix}, \quad q_t=\begin{bmatrix}q_1\\q_2\end{bmatrix}$

$[z_t;q_t]= \begin{bmatrix} z_1\\z_2\\z_3\\q_1\\q_2 \end{bmatrix}$ 

#  对应的 PyTorch 实现

```python
features = torch.cat([z, q, k, v], dim=-1)

i_tilde = i_proj(features)
f_tilde = f_proj(features)
```

其中，假设有 H 个 head：

```python
i_proj = nn.Linear(4 * d, H)
f_proj = nn.Linear(4 * d, H)
```

`nn.Linear` 是 PyTorch 中最基础的**全连接层**（也叫线性层、仿射变换层）。在深度学习中，它负责对输入向量进行线性映射，从而实现特征提取和维度变换。从数学上看，`nn.Linear(in_features, out_features)` 执行的是以下矩阵运算：
$$y = x W^T + b$$
- **$x$（输入）：** 形状为 `(..., in_features)` 的张量。
- **$W$（权重矩阵）：** 形状为 `(out_features, in_features)` 的可学习参数。
- **$b$（偏置向量）：** 形状为 `(out_features,)` 的可学习参数（如果设置 `bias=False` 则没有这一项）。
- **$y$（输出）：** 形状为 `(..., out_features)` 的张量。



#### 第一步：在 `__init__` 中定义层

指定输入维度和输出维度（PyTorch 会自动随机初始化权重 $W$ 和偏置 $b$）：

```python
import torch
import torch.nn as nn

d = 64  # 每个向量的特征维度
H = 8   # 头数 (heads)

# 定义线性层：输入维度 4*64=256，输出维度 8
i_proj = nn.Linear(in_features=4 * d, out_features=H)
```

#### 第二步：在 `forward` 中调用

直接像函数一样传入张量（支持任意批次维度，只对最后一个维度做变换）：
```python
# 假设 batch_size = 32, 序列长度 seq_len = 10
features = torch.randn(32, 10, 4 * d)

# 形状变化: (32, 10, 256) -> (32, 10, 8)
i_tilde = i_proj(features)
```

### 3. `nn.Linear` 与向量拼接（`torch.cat`）的关系

它们的关系可以概括为：**拼接负责“汇总信息”，线性层负责“加权融合与降维”**
#### ① 维度对齐（严丝合缝的接口）

假设 `z, q, k, v` 四个向量的特征维度都是 $d$：

- **`torch.cat([z, q, k, v], dim=-1)`：** 在最后一个维度上把 4 个向量首尾相接，拼成了一个总长度为 **$4d$** 的长向量 `features`。
- **`nn.Linear(4 * d, H)`：** 输入维度必须严格等于拼接后的长度 **`4 * d`**，否则会直接报错（`RuntimeError: mat1 and mat2 shapes cannot be multiplied`）。
#### ② 数学等价性（为什么要先拼再乘？）

在门控机制中，我们希望综合考虑 $z, q, k, v$ 四个状态来决定门控值（比如遗忘门 $\tilde{f}$）。从数学公式上看，这通常写成四个独立矩阵相乘再相加：

$$\tilde{f} = W_{fz} z + W_{fq} q + W_{fk} k + W_{fv} v + b_f$$

如果直接用矩阵分块乘法展开，这个式子**完全等价于**先把向量垂直拼接，再乘以一个拼接后的大权重矩阵：
$$\tilde{f} = \begin{bmatrix} W_{fz} & W_{fq} & W_{fk} & W_{fv} \end{bmatrix} \begin{bmatrix} z \\ q \\ k \\ v \end{bmatrix} + b_f$$
- **工程优势：** 与其定义 4 个独立的 `nn.Linear(d, H)` 分别计算再相加，不如先用 `torch.cat` 拼成一个 $4d$ 的向量，然后只调用 **1 次** `nn.Linear(4 * d, H)`。这样能把 4 次小矩阵乘法合并为 **1 次大矩阵乘法**，在 GPU 上的并行计算效率高得多。
#### ③ 信息交互与投影

拼接本身只是把数据“物理堆叠”在一起，不同向量的特征之间还没有发生任何化学反应。通过 `nn.Linear(4 * d, H)`：

1. **跨向量特征融合：** 输出的每一个 head（共 $H$ 个）都会同时看到 `z, q, k, v` 的所有信息，并根据学习到的权重决定每个部分的重要性。
2. **维度投影（降维/升维）：** 将庞大的 $4d$ 拼接特征压缩（投影）到目标空间维度 $H$，为后续的激活函数（如 `exp` 或 `sigmoid`）做准备。