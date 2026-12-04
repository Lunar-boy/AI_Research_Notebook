FLA的块大小受限于SRAM，所以我们会把状态实例化到HBM，这造成low arithmetic intensity and high GPU memory consumption，也对长文本和预训练造成挑战。

为了解决这个问题，TFLA引入了two levels of sequence parallelism，The first level is the parallelization over the chunks of the sequence, which requires to compute and materialize intermediate states in GPU High Bandwidth memory (HBM). 

The second level is the parallelization within each chunk, which is achieved by tiling the intra chunk attention matrix along the chunk dimension. 

第二层并行可以用更大的块容量，并且减少HBM中存储的中间态。
TFLA also parallelizes over the embedding dimension. This enables arbitrary large head dimensions and results in a massive parallelization over five dimensions.

# Forward Pass.

the intra-chunk 块内 parallel forward pass of the mLSTM (and other linear RNNs) for a chunk k 

$$
\begin{aligned}
\underset{(L_{hq} \times d_{hv})}{\mathbf{H}^{(k)}} &= \underbrace{\left(\underset{(L_{hq} \times d_{qk})}{\mathbf{Q}^{(k)}} \ \underset{(d_{qk} \times L_{kv})}{{\mathbf{K}^{(k)}}^\top} \right) \ \underset{(L_{kv} \times d_{hv})}{\mathbf{V}^{(k)}}}_{\mathbf{H}^{(k)}_\text{intra}} + \underbrace{\underset{(L_{hq} \times d_{qk})}{\mathbf{Q}^{(k)}} \ \underset{(d_{qk} \times d_{hv})}{\mathbf{C}_{k-1}}}_{\mathbf{H}^{(k)}_\text{inter}}
\end{aligned}
$$

