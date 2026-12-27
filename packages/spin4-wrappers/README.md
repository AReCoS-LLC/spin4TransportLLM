# Path A: `spin4-wrappers` (Decoupled Inference Wrappers)

This package cleanly isolates **Path A** (zero-retraining inference-time wrappers:
`OrthogonalSubspaceFilter`, `TahaGaussLeastCurvatureFilter`, `CliffordSentenceReorganizer`)
from **Path B** (`spin4_transport`: Clifford `Spin(4)` frame-transport attention and LQR-OBLTR control dynamics).

- **Dependencies:** Pure NumPy (`numpy>=1.24`) — **zero PyTorch and zero Path B imports**.
- **Purpose:** Allows Path A and Path B to be installed, benchmarked, and evaluated strictly on their own merits.
- **Install standalone:** `pip install ./packages/spin4-wrappers`
