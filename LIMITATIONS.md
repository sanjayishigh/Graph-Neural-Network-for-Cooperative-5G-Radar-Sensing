# Scientific Limitations & Research Disclosures

## 1. Simulation and Synthetic Data Scope

> **Important Disclosure**: This platform is a software simulation and machine learning demonstration developed using synthetic radar observation data. It does **not** interface with physical radar transceiver hardware, electromagnetic front-ends, or commercial 5G cellular communication sidelinks.

The measurements, SNR calculations, Doppler shifts, and detection probabilities are generated through mathematical kinematics and statistical noise models. They serve to explore Graph Neural Network capabilities in multi-sensor fusion, rather than to certify operational radar flight-tracking capabilities.

---

## 2. RF Propagation & Environmental Assumptions

Real-world radar environments present complex electromagnetic phenomena that are simplified in this implementation:

1. **Absence of Multipath & Ground Bounce**: The simulation does not compute ray-tracing for specular or diffuse multipath reflections from terrain, urban structures, or maritime surfaces. In actual operational environments, multipath produces ghost targets and angular scintillation.
2. **Simplified Path-Loss Model**: Path attenuation is modeled with an idealized inverse-distance power relationship ($\propto d^{-3}$ or $d^{-4}$) without frequency-selective fading, shadowing, Rayleigh/Rician channel fading, or atmospheric absorption (e.g., rainfall, humidity).
3. **Additive White Gaussian Noise (AWGN)**: Measurement noise added to range, azimuth, and radial velocity is assumed Gaussian and uncorrelated across sensor stations. Real radar receivers experience non-Gaussian clutter distributions (e.g., K-distribution, Weibull) and correlated interference.
4. **Static Radar Cross Section (RCS)**: Targets are simulated with isotropic or simple random RCS values, omitting Swerling fluctuating target models (Swerling I–IV) that characterize aspect-dependent radar return signatures of maneuvering aircraft.

---

## 3. Kinematic & Geometric Constraints

1. **Single-Target Surveillance**: The model architecture is optimized for resolving single-target tracks with background clutter. Multi-target scenarios requiring simultaneous data association, track initiation, and track splitting (e.g., Joint Probabilistic Data Association or MHT) are outside the current model scope.
2. **Planar 2D Domain**: Sensing is confined to a $100\,\text{m} \times 60\,\text{m}$ 2D Cartesian plane. Real-world airspace surveillance requires 3D coordinates ($X, Y, Z$), elevation angles, Earth curvature correction, and geodetic coordinate transformations (WGS-84).
3. **Fixed Station Geometry**: The GNN model weights and normalized adjacency matrix are trained specifically on a 5-node topology with fixed physical station coordinates. Relocating radar nodes or altering the network to $N \ne 5$ requires rebuilding the graph structure and re-normalizing the adjacency operator.

---

## 4. Communication & Sidelink Assumptions

1. **Zero-Latency Communication**: The simulation assumes that all 5 radar stations exchange local measurements instantaneously within each discrete time frame. Real-world 5G URLLC networks experience packet delay variation (jitter), packet loss, retransmission latency, and channel contention.
2. **Full-Duplex Sidelink Integrity**: Edge connections are modeled as binary links ($1$ if distance $\le 65\,\text{m}$, $0$ otherwise) without dynamic signal-to-interference-plus-noise ratio (SINR) degradation, bandwidth saturation, or security encryption overhead.

---

## 5. Model Generalization Boundaries

As demonstrated by the unseen trajectory evaluation in `RESULTS.md`:
- **Out-of-Distribution Dynamics**: When a target maneuvers near the outer boundaries of the surveillance region where multiple sensors lose line-of-sight simultaneously, the GNN's detection recall decreases (e.g., $66.29\%$ on the unseen trajectory vs. $89.63\%$ on the in-distribution test set).
- **Conservative Classification**: In unfamiliar clutter conditions, the network exhibits a conservative bias (favoring false-negative misses over false alarms).
- **Residual Anchoring**: While the residual correction mechanism prevents catastrophic divergence by anchoring to the confidence-weighted fusion baseline, its maximum error reduction over physical fusion is bounded when all contributing sensors possess low SNR.

