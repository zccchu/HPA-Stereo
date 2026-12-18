# HPA-Stereo

**Sparse Stereo Matching for Remote Sensing via Hypothesis Preservation and Aggregation**

Repeated structures and weak textures in remote sensing images can make several disparities look equally plausible. HPA-Stereo keeps multiple hypotheses and uses their collective support to estimate disparity.

- **Hypothesis preservation.** We retain the original disparity anchors, add candidates from local corrections and distinct matching peaks, and score the original and corrected hypotheses separately. This keeps an accurate match available even when a correction moves away from it.
- **Hypothesis aggregation.** We sum the probability mass around each candidate, giving more weight to nearby disparities. The candidate with the strongest local support becomes the center for weighted disparity regression.
