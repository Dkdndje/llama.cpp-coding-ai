from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

from .base import ModelBase, TextModel, gguf

if TYPE_CHECKING:
    from torch import Tensor


@ModelBase.register("CodingTransformer")
@ModelBase.example("Dkdndje/Coding-AI-1B-Independent")
class CodingAIModel(TextModel):
    """Converter for the custom RMSNorm/paired-RoPE decoder."""

    model_arch = gguf.MODEL_ARCH.CODING_AI

    def set_vocab(self) -> None:
        self._set_vocab_gpt2()

    def set_gguf_parameters(self) -> None:
        super().set_gguf_parameters()
        hp = self.hparams
        self.gguf_writer.add_vocab_size(hp["vocab_size"])
        # TextModel.set_gguf_parameters() already writes the KV head count
        # through find_hparam(["num_key_value_heads", "n_kv_heads"]).
        # GPT2Config exposes attention heads as "n_head", not
        # "num_attention_heads"; indexing the latter here crashes export.
        self.gguf_writer.add_rope_dimension_count(hp["head_dim"])
        self.gguf_writer.add_rope_freq_base(hp["rope_theta"])
        self.gguf_writer.add_layer_norm_rms_eps(hp["rms_norm_eps"])

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # Embedding and output projection are tied. The C++ loader aliases
        # output to token_embd.
        if name == "head.weight":
            return
        yield from super().modify_tensors(data_torch, name, bid)
