import torch

from tools.acrosswam2.vam2_conditioned_flow import conditioned_pair, conditioned_timesteps, future_flow_loss


def test_first_latent_is_clean_and_only_future_receives_noise():
    clean = torch.arange(2 * 3 * 5 * 4 * 6).reshape(2, 3, 5, 4, 6).float()
    noise = torch.ones_like(clean)
    sigma = torch.tensor([.2, .8])
    noisy, target = conditioned_pair(clean, noise, sigma)
    torch.testing.assert_close(noisy[:, :, :1], clean[:, :, :1], rtol=0, atol=0)
    expected = (1 - sigma[:, None, None, None, None]) * clean + sigma[:, None, None, None, None] * noise
    torch.testing.assert_close(noisy[:, :, 1:], expected[:, :, 1:])
    torch.testing.assert_close(target, noise - clean)
    # Current-frame conditioning cannot depend on future supervision.
    changed = clean.clone()
    changed[:, :, 1:] += 10000
    second, _ = conditioned_pair(changed, noise, sigma)
    torch.testing.assert_close(second[:, :, :1], noisy[:, :, :1], rtol=0, atol=0)


def test_token_times_match_native_ti2v_mask_and_context_has_no_loss_gradient():
    shape = (2, 48, 5, 30, 52)
    times = conditioned_timesteps(torch.tensor([.25, .5]), shape)
    assert times.shape == (2, 1950)
    assert torch.equal(times[:, :390], torch.zeros(2, 390))
    assert torch.equal(times[0, 390:], torch.full((1560,), 250.))
    prediction = torch.ones(2, 2, 5, 4, 6, requires_grad=True)
    target = torch.zeros_like(prediction)
    loss = future_flow_loss(prediction, target)
    loss.backward()
    assert loss == 1
    assert torch.count_nonzero(prediction.grad[:, :, :1]) == 0
    assert torch.count_nonzero(prediction.grad[:, :, 1:]) > 0
