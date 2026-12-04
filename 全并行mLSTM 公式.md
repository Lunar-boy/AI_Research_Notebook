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
