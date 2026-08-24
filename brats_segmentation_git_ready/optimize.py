import torch
from monai.losses import DiceLoss


def main():
    loss = DiceLoss(to_onehot_y=True, softmax=True)
    model = torch.nn.Conv3d(in_channels=4, out_channels=4, kernel_size=3, padding=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)

    print("Loss function:", type(loss).__name__)
    print("Optimizer:", type(optimizer).__name__)


if __name__ == "__main__":
    main()

