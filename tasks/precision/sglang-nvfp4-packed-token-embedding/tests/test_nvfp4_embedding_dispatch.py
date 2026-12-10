#!/usr/bin/env python3
"""Extra check written for the benchmark (NOT part of the original change).

The test file that came with the original change only exercises the new
method class directly. This file checks that a mixed-precision checkpoint
description actually selects it for the token embedding layer, that weights
go in through the layer's normal weight loader, and that a lookup through the
layer gives the same numbers as an independent per-element decode.
"""

import struct
import unittest

import torch

from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)

GROUP_SIZE = 16
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _to_bf16(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float32).to(torch.bfloat16))


def _decode_e4m3(byte: int) -> float:
    """Decode one e4m3 byte by hand (sign, 4 exponent bits, 3 mantissa bits)."""
    sign = -1.0 if byte & 0x80 else 1.0
    exp = (byte >> 3) & 0xF
    man = byte & 0x7
    if exp == 0:
        return sign * (man / 8.0) * 2.0**-6
    return sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7)


def _f32(x: float) -> float:
    return struct.unpack("f", struct.pack("f", x))[0]


def reference_rows(packed, scale_bytes, global_scale, ids):
    hidden = packed.shape[1] * 2
    out = torch.zeros(len(ids), hidden, dtype=torch.float32)
    for i, tok in enumerate(ids):
        for c in range(hidden):
            byte = int(packed[tok, c // 2])
            code = (byte & 0x0F) if c % 2 == 0 else (byte >> 4)
            value = _E2M1[code & 0x7]
            if code & 0x8:
                value = -value
            scale = _f32(
                _decode_e4m3(int(scale_bytes[tok, c // GROUP_SIZE])) * global_scale
            )
            out[i, c] = _to_bf16(_f32(value * scale))
    return out


def make_config(quantized_layers, exclude_modules=None):
    return ModelOptMixedPrecisionConfig.from_config(
        {
            # The model loader normally fills this in; an empty map means
            # "no fused layers".
            "packed_modules_mapping": {},
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": None,
                "exclude_modules": exclude_modules or [],
                "quantized_layers": quantized_layers,
            }
        }
    )


NVFP4_EMBED = {
    "model.embed_tokens": {"quant_algo": "NVFP4", "group_size": GROUP_SIZE},
    "model.layers.0.mlp.fc": {"quant_algo": "FP8"},
}


class TestNvFp4EmbeddingDispatch(unittest.TestCase):
    def _embedding(self, config, vocab, hidden, prefix="model.embed_tokens"):
        return VocabParallelEmbedding(
            vocab,
            hidden,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix=prefix,
            enable_tp=False,
            padding_size=1,
        )

    def test_layer_lookup_matches_reference(self):
        vocab, hidden = 40, 96
        layer = self._embedding(make_config(NVFP4_EMBED), vocab, hidden)
        self.assertIsInstance(layer.quant_method, ModelOptNvFp4EmbeddingMethod)

        # The table must stay packed: half a byte per value.
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertEqual(tuple(layer.weight.shape), (vocab, hidden // 2))
        self.assertEqual(layer.weight_scale.dtype, torch.float8_e4m3fn)
        self.assertEqual(
            tuple(layer.weight_scale.shape), (vocab, hidden // GROUP_SIZE)
        )
        stored = sum(p.numel() * p.element_size() for p in layer.parameters())
        self.assertLess(stored, vocab * hidden * 2 * 0.6)

        g = torch.Generator().manual_seed(1234)
        packed = torch.randint(
            0, 256, (vocab, hidden // 2), dtype=torch.uint8, generator=g
        )
        # Every non-negative finite e4m3 code, including the smallest ones.
        scale_bytes = torch.randint(
            0, 0x7F, (vocab, hidden // GROUP_SIZE), dtype=torch.uint8, generator=g
        )
        # Make sure all 16 codes and both nibble positions appear in row 3.
        packed[3, :16] = torch.arange(16, dtype=torch.uint8) * 16 + torch.arange(
            15, -1, -1, dtype=torch.uint8
        )
        global_scale = 0.03125

        params = dict(layer.named_parameters())
        params["weight"].weight_loader(params["weight"], packed)
        params["weight_scale"].weight_loader(
            params["weight_scale"], scale_bytes.view(torch.float8_e4m3fn)
        )
        # Checkpoints store the per-table scale as a 0-dim tensor.
        params["weight_scale_2"].weight_loader(
            params["weight_scale_2"], torch.tensor(global_scale)
        )
        layer.quant_method.process_weights_after_loading(layer)

        ids = torch.tensor([[3, 0, 39, 3], [17, 17, 8, 1]])
        got = layer.quant_method.embedding(layer, ids)
        self.assertEqual(tuple(got.shape), (2, 4, hidden))
        self.assertEqual(got.dtype, torch.bfloat16)

        # A lookup must not leave an unpacked copy of the table on the layer.
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertEqual(tuple(layer.weight.shape), (vocab, hidden // 2))
        held = sum(
            t.numel() * t.element_size()
            for t in list(layer.parameters()) + list(layer.buffers())
        )
        self.assertLess(held, vocab * hidden * 2 * 0.6)

        expected = reference_rows(
            packed, scale_bytes, global_scale, ids.reshape(-1).tolist()
        )
        torch.testing.assert_close(
            got.reshape(-1, hidden).float(), expected, rtol=0, atol=0
        )

    def test_unlisted_embedding_stays_full_precision(self):
        config = make_config({"model.layers.0.mlp.fc": {"quant_algo": "NVFP4"}})
        layer = self._embedding(config, 12, 32)
        self.assertNotIsInstance(layer.quant_method, ModelOptNvFp4EmbeddingMethod)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (12, 32))

    def test_excluded_embedding_stays_full_precision(self):
        config = make_config(NVFP4_EMBED, exclude_modules=["model.embed_tokens"])
        layer = self._embedding(config, 12, 32)
        self.assertNotIsInstance(layer.quant_method, ModelOptNvFp4EmbeddingMethod)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        self.assertEqual(tuple(layer.weight.shape), (12, 32))

    def test_output_head_is_not_given_the_embedding_method(self):
        config = make_config(NVFP4_EMBED)
        head = ParallelLMHead(
            12,
            32,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="lm_head",
            enable_tp=False,
            padding_size=1,
        )
        self.assertNotIsInstance(head.quant_method, ModelOptNvFp4EmbeddingMethod)


if __name__ == "__main__":
    unittest.main(verbosity=2)
