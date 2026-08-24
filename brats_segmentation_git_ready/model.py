import torch
from monai.networks.nets import UNet


def main():
    model = UNet(
        spatial_dims=3,
        in_channels=4,
        out_channels=4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )

    dummy_input = torch.randn(1, 4, 64, 64, 64)
    output = model(dummy_input)
    print("Output shape:", output.shape)


if __name__ == "__main__":
    main()
