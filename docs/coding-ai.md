# Coding-AI custom GGUF architecture

This fork adds the `coding_ai` GGUF architecture for the `CodingTransformer` checkpoint in `Dkdndje/Coding-AI-1B-Independent`.

The implementation intentionally does **not** alias the checkpoint to Llama. Its decoder is:

- token embedding with tied output projection;
- pre-norm residual blocks;
- RMSNorm (`eps=1e-6` in the trained config);
- fused Q/K/V projection in Q, K, V order;
- adjacent-pair RoPE (`LLAMA_ROPE_TYPE_NORM`), matching the training implementation's `rotate_half`;
- causal attention;
- single-branch MLP: `fc2(silu(fc1(x)))`, not gated SwiGLU;
- final RMSNorm.

The converter expects HF-style `config.json` plus the original `tokenizer.json` and a state dict whose names match `src/coding_ai/model.py`. The output is a custom `coding_ai` GGUF and requires this fork (or a future upstream implementation) for inference. An unmodified llama.cpp binary will reject it.
