```
def compute_chunkwise_log_gates_vecB_vecA(
	vecI: torch.Tensor, #(B, NH, S) 三维张量 对应输入门
	vecF: torch.Tensor, #(B, NH, S) 对应输出门/遗忘门
	chunk_size: int, # 其中Batch size为同时处理的序列数量
): # NH 为每条序列的Head数， Sequence Length 为每条序列的token数量

	B, NH, S = vecI.shape #Tuple Unpacking返回一个三维元组并分布赋值
	assert S % chunk_size == 0
	_device = vecI.device
	NC = S // chunk_size #Number of chunks
	L = chunk_size

	vecF_logsig = logsigmoid(vecF.to(dtype=torch.float32))
	
	
	vecF_logsig_chunked = rearrange(vecF_logsig, "b nh (nc l) -> b nh nc l", nc=NC, l=L)
	
	
	vecB = vecF_logsig_chunked.cumsum(dim=-1)
	
	# compute vecA
	vecI_chunked = rearrange(vecI, "b nh (nc l) -> b nh nc l", nc=NC, l=L)

	vecA = (
		torch.cat(
			[
				vecF_logsig_chunked[..., 1:].flip(-1).cumsum(-1).flip(-1),
				torch.zeros((B, NH, NC, 1), device=_device, dtype=torch.float32),
			],
			dim=-1
		)
		+ vecI_chunked
	) #(B ,NH, NC, L)
	return vecB, vecA
```

访问`vecF[0,1,4]`就是第一个Batch 第二个Head的第五个token对应的遗忘门

把张量转换为FP32可以提高累计求和精度，减少FP16带来的舍入误差

logsigmoid数值上等价于torch.log(torch.sigmoid(vecF))

这里的rearrange() 是einops库提供的张量维度操作函数

`"b nh (nc l) -> b nh nc l"` 表示要把S拆为nc和l
等价于pytroch中的`vecF_logsig_chunked = vecF_logsig.reshape(B, NH, NC, L)`
但rearrange优势在于能更直观的表达张量维度之间的数学关系

cumsum是cumulative sum 累积求和，也称inclusive Prefix sum包含当前位置的前缀和
dim=-1是按最后一个维度计算，即L，对应公式
$$
\begin{bmatrix}
\bar{f}_1 \\
\bar{f}_2 \\
\bar{f}_3 \\
\bar{f}_4
\end{bmatrix}
\xrightarrow{\ \text{cumsum}\ }
\begin{bmatrix}
\bar{f}_1 \\
\bar{f}_1 + \bar{f}_2 \\
\bar{f}_1 + \bar{f}_2 + \bar{f}_3 \\
\bar{f}_1 + \bar{f}_2 + \bar{f}_3 + \bar{f}_4
\end{bmatrix}
$$

`vecF_logsig_chunked[..., 1:]` `...`表示保留前面的所有维度，`1:`表示最后一个维度从索引1开始取值。

`.flip(-1)`沿最后一个维度反转元素顺序，这样做因为pytorch的cumsum默认从左向右计算，而我们要反向累积从当前token加到末尾


```
	# unstable vecA computation:

	 vecA = vecB[..., -1:] - vecB + vecI_chunked  # (B, NH, NC, L)
```

... 代表保留前面的维度 B NH NC, -1取最后一个维度的最后一个元素，None 插入一个新的长为1的维度 ,之前为L
`vecB[..., -1, None]`等价于 `vecB[..., -1].unsqueeze(-1)` `vecB[..., -1:]`
