# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


def _rand_tile_dram(device, *shape):
    """A float32, TILE-layout, DRAM tensor of the given shape (values are arbitrary)."""
    return ttnn.from_torch(
        torch.randn(*shape, dtype=torch.float32) * 0.1,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize(
    "BH, NC, H, seq_len",
    [
        (8, 2, 4, 256),  # B = 2, T = NC*C (no chunk padding)
        (4, 2, 4, 200),  # B = 1, T < NC*C and not a tile multiple (exercises the pad-tail skip)
    ],
)
def test_gated_delta_attn_seq_token_major_output_matches_legacy(device, BH, NC, H, seq_len):
    """token_major_output is a pure output-layout relocation of the legacy head-major output.

    The writer scatters each head's chunk output into a token-major [B, seq_len, H*Dv] tensor
    instead of the legacy head-major [BH, NC, C, Dv], folding the head->token permute into the
    write. Because it only relocates values (never recomputes them), the token-major output must
    be bit-identical to the legacy output re-laid-out on the host — regardless of the (arbitrary)
    input values. This checks the head/batch mapping and the padding-tail skip.
    """
    C = Dk = Dv = 128  # the kernel requires all three == 32*4
    B = BH // H

    # The 8 chunk-parallel delta-rule inputs, with the op's validated shapes. Values are arbitrary:
    # both runs share them, so equality holds iff the relocation is correct.
    args = (
        _rand_tile_dram(device, BH, NC, C, C),  # L_unit
        _rand_tile_dram(device, BH, NC, C, Dv),  # v_beta_sc
        _rand_tile_dram(device, BH, NC, C, Dk),  # k_bd_sc
        _rand_tile_dram(device, BH, NC, C, C),  # intra_attn
        _rand_tile_dram(device, BH, NC, C, Dk),  # q_decay
        _rand_tile_dram(device, BH, NC, Dk, C),  # k_decay_t
        _rand_tile_dram(device, BH, NC, 1, 1),  # dl_exp
        _rand_tile_dram(device, BH, NC, C, 32),  # L_inv: [BH, NC, C, 32] (one 32-col tile per Ct block)
    )
    initial_state = _rand_tile_dram(device, BH, Dk, Dv)

    out_legacy, _ = ttnn.transformer.gated_delta_attn_seq(*args, initial_state=initial_state)
    out_tm, _ = ttnn.transformer.gated_delta_attn_seq(
        *args, initial_state=initial_state, token_major_output=True, num_v_heads=H, seq_len=seq_len
    )

    legacy = ttnn.to_torch(out_legacy)  # [BH, NC, C, Dv]
    token_major = ttnn.to_torch(out_tm)  # [B, seq_len, H*Dv]

    # Re-lay-out the legacy head-major output to token-major: bh = b*H + h, T = NC*C (pre-pad).
    reference = (
        legacy.reshape(B, H, NC * C, Dv)[:, :, :seq_len, :]  # [B, H, seq_len, Dv]
        .permute(0, 2, 1, 3)  # [B, seq_len, H, Dv]
        .reshape(B, seq_len, H * Dv)  # [B, seq_len, H*Dv]
    )

    # Pure relocation -> bit-identical (equal_nan since arbitrary inputs may produce NaN in both runs).
    torch.testing.assert_close(token_major, reference, atol=0.0, rtol=0.0, equal_nan=True)
