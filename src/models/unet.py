from typing import Tuple

import torch
import torch.nn as nn


def double_ConvReLu_block(num_channel_in: int, num_channel_out: int) -> nn.Sequential:
    """
    Applies a block of a convolution and ReLu layer two times consecutively.
    The first convolution changes the amount of channels (channel_in -> channel_out) whereas the 2nd does not (channel_out -> channel_out)
    """
    return nn.Sequential(
        nn.Conv2d(num_channel_in, num_channel_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(num_channel_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_channel_out, num_channel_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(num_channel_out),
        nn.ReLU(inplace=True),
    )


class encoding_block(nn.Module):
    def __init__(self, num_channel_in: int, num_channel_out: int) -> None:
        super(encoding_block, self).__init__()

        self.conv_block = double_ConvReLu_block(num_channel_in, num_channel_out)
        self.pooling = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res_conv = self.conv_block(x)
        res_pool = self.pooling(res_conv)

        return res_conv, res_pool


class decoding_block(nn.Module):
    def __init__(self, num_channel_in: int, num_channel_out: int) -> None:
        super(decoding_block, self).__init__()

        self.conv_block = double_ConvReLu_block(num_channel_in, num_channel_out)
        self.up_conv = nn.ConvTranspose2d(
            num_channel_in, num_channel_out, kernel_size=2, stride=2
        )

    def forward(
        self, x: torch.Tensor, encoding_data: torch.Tensor, concat_dim: int = 1
    ) -> torch.Tensor:
        res_up_conv_t = self.up_conv(x)
        out = self.conv_block(
            torch.concat((encoding_data, res_up_conv_t), dim=concat_dim)
        )

        return out


class UNet(nn.Module):
    """
    Implements a U-net following the descriptions in https://arxiv.org/pdf/1505.04597
    and https://debuggercafe.com/unet-from-scratch-using-pytorch/.

    Currently only takes square images with RGB format whose size is a power of 2 as input.
    Input must be up-/downsampled accordingly.
    Automatically adds layers halfing the dimension at every step until size is (32, 32).

    example for input size (3, 256, 256):
        down:
            - (3, 256, 256) -ConvReLuBlock-> (64, 256, 256) -maxPool-> (64, 128, 128)
            - (64, 128, 128) -ConvReLuBlock-> (128, 128, 128) -maxPool-> (128, 64, 64)
            - (128, 64, 64) -ConvReLuBlock-> (256, 64, 64) -maxPool-> (256, 32, 32)
        bottleneck:
            - (256, 32, 32) -ConvReLuBlock> (512, 32, 32)
        up:
            - (512, 32, 32) -UpConvConcat3-> (512, 64, 64)
            - (512, 64, 64) -ConvReLuBlock-> (256, 64, 64) -UpConvConcat2-> (256, 128, 128)
            - (256, 128, 128) -ConvReLuBlock-> (128, 128, 128) -UpConvConcat1-> (128, 256, 256)
        final:
            - (128, 256, 256) -ConvReLuBlock-> (64, 256, 256) -Conv-> (1, 256, 256)

    """

    def __init__(self, size: int, num_classes: int) -> None:
        super().__init__()

        if size & (size - 1) and size != 0:
            raise Exception(
                f"UNet initialization: given size ({size}) is not a power of 2"
            )

        # used to infer #steps needed to reach img size 32 in bottleneck
        log_size = int(torch.log2(torch.tensor(size)).item())

        self.down = nn.ModuleList([encoding_block(3, 64)])
        # starts at i=6 because 2**6 = 64, ends at log_size to reduce img size to 32
        self.down.extend(
            [encoding_block(2**i, 2 ** (i + 1)) for i in range(6, log_size)]
        )

        self.bottleneck = nn.ModuleList(
            [double_ConvReLu_block(size, 2 ** (log_size + 1))]
        )

        # ends at i=6 because 2**6 = 64, starts with log_size to restore original img size
        self.up = nn.ModuleList(
            [decoding_block(2 ** (i + 1), 2**i) for i in range(log_size, 5, -1)]
        )

        self.out = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # concat during decoding needs to be along dim 1 if batched
        is_batched = len(x.shape) == 4
        concat_dim = int(is_batched)  # cleaner than using is_batched

        encoding_data_cache = []

        for encoder in self.down:
            encoding_data, x = encoder(x)
            encoding_data_cache.append(encoding_data)

        for bottleneck_layer in self.bottleneck:
            x = bottleneck_layer(x)

        for decoder, encoding_data in zip(self.up, reversed(encoding_data_cache)):
            x = decoder(x, encoding_data=encoding_data, concat_dim=concat_dim)

        x = self.out(x)

        return x
