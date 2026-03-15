# RWKV: Reinventing RNNs for the Transformer Era

Part of the "Build in Public" series deconstructing core AI architectures from first principles in pure PyTorch.

This project implements **RWKV (Receptance Weighted Key Value)**, a hybrid architecture that combines the best of Transformers and RNNs: parallelizable training like Transformers and O(1) memory inference like RNNs.

## Structure

*   `rwkv_layer.py`: The core RWKV implementation featuring:
    *   `RWKVTimeMixer`: Time mixing module (attention equivalent) with parallel training and recurrent inference modes
    *   `RWKVChannelMixer`: Channel mixing module (FFN equivalent) with squared ReLU activation
    *   `RWKVBlock`: Complete RWKV block combining time and channel mixing
    *   `RWKV`: Full model with token embedding, stacked blocks, and autoregressive generation
*   `rwkv_benchmark.py`: Empirical benchmark comparing RWKV against Transformer and LSTM baselines.

## Running the Code

1.  Make sure you have PyTorch and Matplotlib installed.
2.  Run the benchmark:
    ```bash
    python rwkv_benchmark.py
    ```
3.  Upon completion, it saves:
    *   `rwkv_benchmark.png`: Training curves and inference benchmark plots.
    *   `benchmark_results.txt`: Raw metrics for loss, accuracy, and latency.

## Key Insights

*   **Parallel Training**: RWKV's time mixing can be computed in parallel during training using a cumulative sum trick.
*   **O(1) Inference**: During autoregressive generation, RWKV maintains a constant-size hidden state.
*   **Linear Attention Connection**: RWKV is mathematically equivalent to linear attention with a specific kernel function.

## The Series

*   **Part 1: The Math of Linear Attention** — Understanding how attention can be rewritten as a linear recurrence, the WKV operator, and time mixing theory.
*   **Part 2: Pure PyTorch Implementation** — Building the time mixing and channel mixing modules, implementing both parallel and recurrent execution modes.
*   **Part 3: Benchmarking Efficiency** — Comparing RWKV against Transformer and LSTM on sequence modeling tasks.

## References

*   [RWKV: Reinventing RNNs for the Transformer Era](https://arxiv.org/abs/2305.13048) (Peng et al., 2023)
*   [Official RWKV GitHub](https://github.com/BlinkDL/RWKV-LM)
