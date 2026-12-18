**`Reduce Sum`（归约求和）是指将一个多维数组、张量或数据集合沿着指定的维度（轴）进行累加，从而将其“降维”为一个更低维度的数据结构或单个标量的操作**。 


在张量计算中，这通常被称为 `reduce_sum` 或 `sum`。它用于计算矩阵在特定方向上的元素总和。

- **核心参数：**
    - **`axis`（或 `dim`）**：指定要压缩求和的维度。如果不指定（`None`），则对所有元素求和并返回一个标量。
    - **`keepdims`（或 `keepdim`）**：布尔值。如果为 `True`，被求和的维度会保留且长度变为 `1`，方便后续进行广播（Broadcasting）运算。

```python
    import tensorflow as tf
    
    # 形状为 (2, 3) 的二维张量
    x = tf.constant([[1, 1, 1], 
                     [1, 1, 1]])
    
    tf.reduce_sum(x)          # 6 (所有元素相加)
    tf.reduce_sum(x, axis=0)  # [2, 2, 2] (按列相加，压缩行维度)
    tf.reduce_sum(x, axis=1)  # [3, 3] (按行相加，压缩列维度)
```
