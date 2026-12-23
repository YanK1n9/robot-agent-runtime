"""The fast decoding path must give the same numbers as the standard one."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from robot_agent.llm_server import grouped_attention


def test_grouped_attention_matches_repeated_keys():
    torch.manual_seed(0)
    batch, groups, share, seen, size = 3, 2, 4, 11, 8
    query = torch.randn(batch, groups * share, 1, size)
    key, value = torch.randn(2, batch, groups, seen, size)
    mask = torch.ones(batch, 1, 1, seen, dtype=torch.bool)
    mask[0, ..., :5] = False      # left padding
    fast, _ = grouped_attention(SimpleNamespace(), query, key, value, mask, scaling=size ** -.5)
    slow = torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(share, 1), value.repeat_interleave(share, 1), attn_mask=mask)
    torch.testing.assert_close(fast, slow.transpose(1, 2))
