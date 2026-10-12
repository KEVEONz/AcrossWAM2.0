import torch

from starVLA.model.framework.acrosswam2.vam2_real_bridge import (
    NATIVE_HEIGHT,
    NATIVE_WIDTH,
    native_resize_crop,
    native_spatial_transform,
)


def test_square_libero_frame_maps_to_native_center_band():
    spatial = native_spatial_transform(256, 256)
    assert spatial["native_hw"] == [NATIVE_HEIGHT, NATIVE_WIDTH]
    assert spatial["scale"] == NATIVE_WIDTH / 256
    x0, y0, x1, y1 = spatial["source_crop_box_xyxy"]
    assert (x0, x1) == (0.0, 256.0)
    assert abs((y0 + y1) / 2 - 128.0) < 1e-6
    assert abs((y1 - y0) - NATIVE_HEIGHT / spatial["scale"]) < 1e-6


def test_native_resize_crop_shape_and_range():
    frames = torch.rand(2, 3, 256, 256)
    out = native_resize_crop(frames)
    assert out.shape == (2, 3, NATIVE_HEIGHT, NATIVE_WIDTH)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    constant = native_resize_crop(torch.full((1, 3, 256, 256), 0.5))
    assert torch.allclose(constant, torch.full_like(constant, 128 / 255), atol=1 / 255)
