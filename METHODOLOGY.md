# Scientific Methodology & Model Formulation

## 1. Problem Formulation: Multi-Static Cooperative Radar Sensing

In distributed multi-static radar sensing, $N$ spatial radar stations $\mathbf{s}_i = (s_{i,x}, s_{i,y}) \in \mathbb{R}^2$ ($i \in \{0, \dots, N-1\}$) monitor a shared surveillance area. When an airborne target is located at ground-truth position $\mathbf{p}^* = (x^*, y^*) \in \mathbb{R}^2$, each sensor measures:

1. **Euclidean Range**: $d_i = \|\mathbf{p}^* - \mathbf{s}_i\|_2 + \epsilon_{r,i}$, with $\epsilon_{r,i} \sim \mathcal{N}(0, \sigma_r^2)$
2. **Azimuth Angle**: $\theta_i = \arctan2(y^* - s_{i,y}, x^* - s_{i,x}) + \epsilon_{\theta,i}$, with $\epsilon_{\theta,i} \sim \mathcal{N}(0, \sigma_\theta^2)$
3. **Radial Doppler Velocity**: $v_{r,i} = \mathbf{v}^* \cdot \frac{\mathbf{p}^* - \mathbf{s}_i}{\|\mathbf{p}^* - \mathbf{s}_i\|} + \epsilon_{v,i}$, with $\epsilon_{v,i} \sim \mathcal{N}(0, \sigma_v^2)$
4. **Signal-to-Noise Ratio (SNR)**:
   $$\text{SNR}_i = 10 \log_{10}\left(\frac{P_t G^2 \lambda^2 \sigma_{\text{RCS}}}{(4\pi)^3 d_i^4 k T_0 B F}\right)$$
   In simulated 2D coordinates, this is modeled via the geometric attenuation relation:
   $$\text{SNR}_i = 10 \log_{10}\left(\frac{\sigma_{\text{RCS}} \cdot 10^6}{d_i^3 + 1}\right) + \eta_i$$

### Challenges in Single-Station Estimation
Each station derives a local position estimate:
$$\hat{\mathbf{p}}_i = \begin{bmatrix} s_{i,x} + \tilde{d}_i \cos \tilde{\theta}_i \\ s_{i,y} + \tilde{d}_i \sin \tilde{\theta}_i \end{bmatrix}$$

Because radar angular measurement errors produce transverse positional errors that grow linearly with distance ($\Delta \approx d_i \cdot \epsilon_\theta$), individual radar stations suffer from poor cross-range resolution at extended distances, sensor occlusion, and false alarms from environmental clutter.

---

## 2. Graph Construction & Message Passing

We model the sensor collective as an undirected attributed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{X})$, where:
- $\mathcal{V} = \{v_0, v_1, v_2, v_3, v_4\}$ represents the 5 radar stations.
- $\mathcal{E}$ represents the inter-station 5G communication sidelinks established within communication radius $R_c = 65.0\,\text{m}$.
- $\mathbf{X} \in \mathbb{R}^{5 \times 7}$ denotes the node feature matrix.

### Graph Convolutional Network (GCN) Layer
Following Kipf & Welling (ICLR 2017), message passing aggregates feature information between adjacent nodes through spectral graph convolution:

$$\mathbf{H}^{(l+1)} = \sigma\left( \mathbf{\hat{A}} \mathbf{H}^{(l)} \mathbf{W}^{(l)} + \mathbf{b}^{(l)} \right)$$

where:
1. $\mathbf{\tilde{A}} = \mathbf{A} + \mathbf{I}_N$ is the adjacency matrix with added self-loops.
2. $\mathbf{\tilde{D}}_{ii} = \sum_j \mathbf{\tilde{A}}_{ij}$ is the diagonal degree matrix of $\mathbf{\tilde{A}}$.
3. $\mathbf{\hat{A}} = \mathbf{\tilde{D}}^{-\frac{1}{2}} \mathbf{\tilde{A}} \mathbf{\tilde{D}}^{-\frac{1}{2}}$ is the symmetric normalized adjacency matrix.
4. $\sigma(\cdot)$ denotes the element-wise Rectified Linear Unit (ReLU) activation.

### Two-Layer Cooperative Architecture
- **Input Layer**: $\mathbf{H}^{(0)} = \mathbf{X}_{\text{norm}} \in \mathbb{R}^{5 \times 7}$, standardized using population statistics:
  $$\mathbf{X}_{\text{norm}} = \frac{\mathbf{X} - \boldsymbol{\mu}_x}{\boldsymbol{\sigma}_x}$$
- **Conv 1**: $\mathbf{H}^{(1)} = \text{ReLU}\left( \mathbf{\hat{A}} \mathbf{H}^{(0)} \mathbf{W}_1 + \mathbf{b}_1 \right)$, with $\mathbf{W}_1 \in \mathbb{R}^{7 \times 32}$.
- **Conv 2**: $\mathbf{H}^{(2)} = \text{ReLU}\left( \mathbf{\hat{A}} \mathbf{H}^{(1)} \mathbf{W}_2 + \mathbf{b}_2 \right)$, with $\mathbf{W}_2 \in \mathbb{R}^{32 \times 64}$.
- **Readout / Global Pooling**: Permutation-invariant mean pooling aggregates all sensor node embeddings into a unified graph-level feature:
  $$\mathbf{h}_{\text{graph}} = \frac{1}{5} \sum_{i=0}^{4} \mathbf{h}_i^{(2)} \in \mathbb{R}^{64}$$

---

## 3. Residual Correction Formulation

Instead of training the neural network to predict absolute target coordinates directly from scratch—which often suffers from high variance and slow convergence—we employ a **physics-guided residual formulation**.

### Baseline: Confidence-Weighted Sensor Fusion
We first compute a classical confidence-weighted fusion coordinate:
$$\mathbf{p}_{\text{fusion}} = \frac{\sum_{i=0}^{4} c_i \cdot \hat{\mathbf{p}}_i}{\sum_{i=0}^{4} c_i}$$
where $c_i = \text{node\_features}[i, 6]$ is the sensor's local detection confidence score.

### Residual Network Heads
From the graph embedding $\mathbf{h}_{\text{graph}}$, two specialized heads are evaluated in parallel:

1. **Target Detection Head**:
   $$z_{\text{det}} = \mathbf{W}_{d2} \cdot \text{ReLU}(\mathbf{W}_{d1} \mathbf{h}_{\text{graph}} + \mathbf{b}_{d1}) + b_{d2}$$
   $$P(\text{target}) = \text{Sigmoid}(z_{\text{det}}) = \frac{1}{1 + e^{-z_{\text{det}}}}$$
   A threshold of $0.5$ classifies target presence vs. noise/clutter.

2. **Residual Localization Head**:
   $$\Delta \mathbf{z} = \mathbf{W}_{c2} \cdot \text{ReLU}(\mathbf{W}_{c1} \mathbf{h}_{\text{graph}} + \mathbf{b}_{c1}) + \mathbf{b}_{c2} \in \mathbb{R}^2$$
   Unnormalizing using target standard deviation $\boldsymbol{\sigma}_y$:
   $$\Delta \mathbf{p} = \begin{bmatrix} \Delta z_x \cdot \sigma_{y,x} \\ \Delta z_y \cdot \sigma_{y,y} \end{bmatrix}$$

### Final Position Estimate
$$\mathbf{p}_{\text{GNN}} = \mathbf{p}_{\text{fusion}} + \Delta \mathbf{p}$$

This residual formulation guarantees that the neural network only needs to learn the complex non-linear geometric bias and multipath noise offset, anchoring its base performance to a mathematically rigorous physical fusion baseline.

---

## 4. Multi-Task Training Objective

The model was trained end-to-end on 7,000 synthetic frames (from a 10,000-frame dataset with a 70/15/15 train/val/test split) using a composite loss function:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{det}} \mathcal{L}_{\text{BCE}}(P(\text{target}), y_{\text{det}}) + \lambda_{\text{loc}} \cdot y_{\text{det}} \cdot \mathcal{L}_{\text{SmoothL1}}(\Delta \mathbf{p}, \mathbf{p}^* - \mathbf{p}_{\text{fusion}})$$

where:
- $\mathcal{L}_{\text{BCE}}$ is Binary Cross-Entropy loss for detection.
- $\mathcal{L}_{\text{SmoothL1}}$ is Huber / Smooth-L1 loss computed only on frames where a valid target is present ($y_{\text{det}} = 1$).
- $\lambda_{\text{det}} = 1.0$, $\lambda_{\text{loc}} = 1.0$.

The Adam optimizer was used with an initial learning rate of $10^{-3}$ and weight decay of $10^{-4}$.

