import numpy as np
import torch

from starVLA.model.framework.latent_world.runtime.output_mapper import map_policy_infer_output


def test_bfloat16_actions_and_intermediates_are_transportable():
    actions = torch.tensor([[[1.5, -0.5]]], dtype=torch.bfloat16)
    intermediates = {"nested": [torch.tensor([2.0], dtype=torch.bfloat16)]}

    result = map_policy_infer_output(actions, intermediates)

    assert result["normalized_actions"].dtype == np.float32
    np.testing.assert_array_equal(result["normalized_actions"], [[[1.5, -0.5]]])
    assert result["intermediates"]["nested"][0].dtype == np.float32
    np.testing.assert_array_equal(result["intermediates"]["nested"][0], [2.0])


def test_float32_actions_keep_their_dtype():
    result = map_policy_infer_output(torch.tensor([[[0.25]]], dtype=torch.float32))

    assert result["normalized_actions"].dtype == np.float32
    np.testing.assert_array_equal(result["normalized_actions"], [[[0.25]]])
