import pytest
import torch
import torch.nn as nn

from imunne.cu_net import complex_pytorch_functions as cpf
from imunne.cu_net import complex_pytorch_layers as cpl
from imunne.cu_net.complex_unet import Complex2DtUNet, Encoder


def small_unet(res_connection=False):
    return Complex2DtUNet(dim=3, n_filters=4, n_enc_stages=3, res_connection=res_connection, truncate_batch=True)


def random_video(frames=8, size=16):
    return torch.randn(frames, size, size, dtype=torch.complex64)


def test_complex_conv_is_complex_multiplication():
    conv = cpl.ComplexConv3d(1, 1, kernel_size=1, bias=False)
    with torch.no_grad():
        conv.conv_r.weight.fill_(2.0)
        conv.conv_i.weight.fill_(3.0)
    x = torch.randn(1, 1, 2, 2, 2, dtype=torch.complex64)
    assert torch.allclose(conv(x), (2 + 3j) * x)


def test_complex_lrelu_acts_on_real_and_imaginary_parts_separately():
    x = torch.tensor([1.0 - 2.0j, -3.0 + 4.0j])
    out = cpf.complex_lrelu(x)
    assert torch.allclose(out.real, nn.functional.leaky_relu(x.real))
    assert torch.allclose(out.imag, nn.functional.leaky_relu(x.imag))


def test_complex_avg_pool_averages_each_part():
    x = torch.ones(1, 1, 2, 2, 2, dtype=torch.complex64) * (1 + 2j)
    assert torch.allclose(cpf.complex_avg_pool2d(x, kernel_size=2), torch.tensor(1 + 2j).reshape(1, 1, 1, 1, 1))


def test_complex_max_pool_keeps_the_entry_of_largest_magnitude():
    x = torch.zeros(1, 1, 2, 2, 2, dtype=torch.complex64)
    x[0, 0, 1, 0, 1] = 3 - 4j
    x[0, 0, 0, 0, 0] = 1 + 1j
    assert cpf.complex_max_pool2d(x, kernel_size=2).squeeze() == 3 - 4j


@pytest.mark.parametrize("frames,size", [(8, 16), (12, 24), (10, 32)])
def test_unet_preserves_video_shape_and_stays_complex(frames, size):
    out = small_unet()(random_video(frames, size))
    assert out.shape == (frames, size, size)
    assert out.is_complex()


def test_unet_needs_at_least_eight_frames():
    """Three pooling stages each halve the frames, so this limit is real and worth documenting."""
    with pytest.raises(RuntimeError, match="smaller than kernel size"):
        small_unet()(random_video(frames=4))


def test_unet_gradient_reaches_every_parameter():
    net = small_unet()
    net(random_video()).abs().sum().backward()
    missing = [name for name, p in net.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing


def test_residual_connection_adds_the_input():
    net = small_unet(res_connection=True)
    for param in net.parameters():
        nn.init.zeros_(param)
    x = random_video()
    assert torch.allclose(net(x), x)


@pytest.mark.parametrize("bias", [False, True])
def test_encoder_forwards_bias_to_its_convolutions(bias):
    encoder = Encoder(dim=3, n_ch_in=1, n_enc_stages=2, n_convs_per_stage=1, n_filters=2, bias=bias)
    convs = [m for m in encoder.modules() if isinstance(m, nn.Conv3d)]
    assert convs and all((c.bias is not None) == bias for c in convs)
