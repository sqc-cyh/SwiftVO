# SwiftVO

**SwiftVO is a monocular visual odometry algorithm generated through heuristic learning.** Its 9,093-byte Python implementation estimates yaw, forward motion and lateral motion from a single camera stream. Pose estimation uses **one CPU thread per camera stream** and requires **no GPU**. NumPy is the only dependency.

On seven [VBR](https://rvp-group.net/slam-dataset.html) development routes totaling 86,678 frames, SwiftVO estimated poses at **91.13 FPS**. Mean absolute trajectory error (ATE) was **2.73 m** with **100% coverage**.

https://github.com/user-attachments/assets/237eee3c-fc1a-4d8f-802f-eba56a5e6588

[Download the original MP4](media/VBR_Heuristic_CPU_4up.mp4?raw=true) · 36 seconds · 1080p · 40 MB

The teal line tracks SwiftVO, labeled *Heuristic* in the video. The gray line shows ground truth. The top row shows Ciampino 1 and Colosseo 0. The bottom row shows Campus 1 and Pincio 0.

## VBR evaluation

The demo and results use [`swiftvo.py`](swiftvo.py). All seven routes contributed to development and calibration. Performance on unseen routes remains unmeasured.

| VBR route | ATE (m) ↓ |
|:--|--:|
| Ciampino 1 | 2.62 |
| Colosseo 0 | 1.42 |
| Campus 1 | 1.70 |
| Pincio 0 | 1.23 |
| Diag 0 | 5.81 |
| Spagna 0 | 3.90 |
| Campus 0 | 2.43 |
| **Mean ATE** | **2.73** |

Each full trajectory was aligned to ground truth once using Sim(3). The reported mean ATE gives equal weight to each route’s root mean square position error.

## CPU and memory

In a separate test on 128 real VBR frames, the entire process peaked at **64 MiB** with sequential image loading and **109 MiB** with four additional image-loading threads. Both measurements include Python, NumPy and image buffers. Pose estimation stayed single-threaded and produced identical trajectories in both runs.

For one camera stream, we recommend a desktop with a **4-core CPU and 8 GB of RAM**. Allow **256–512 MiB per stream** for headroom. Actual throughput depends on the CPU.

## Quick start

Install NumPy with `python -m pip install numpy`. The following example takes an iterable of RGB or BGR frames in time order.

```python
import numpy as np
from swiftvo import Agent

def track(frames):
    agent = Agent()
    for frame in frames:
        assert frame.shape == (288, 512, 3) and frame.dtype == np.uint8
        pose = agent.step(frame.copy())
        x, z = pose[0, 3], pose[2, 3]
        yaw = np.arctan2(pose[0, 2], pose[0, 0])
        yield x, z, yaw
```

Use a fresh agent for each route. The compact implementation keeps a view of the previous input, so the example copies each frame to support decoders that reuse a buffer. Each step returns a cumulative 4 × 4 pose relative to the start. Translation is in the model's native units and yaw is in radians.

## How it works

1. **Match image strips.** SwiftVO uses the green channel, compensates for vertical offsets and estimates horizontal displacement on an 18 × 30 grid.
2. **Fit planar motion.** A robust fit estimates yaw from the upper image. The remaining flow in the lower image separates forward motion from lateral motion.
3. **Correct and integrate.** Matches over 1, 4 and 12 frames and running motion statistics feed three linear corrections with 1,065 coefficients in total. SwiftVO integrates the corrected motion in the X–Z plane.
