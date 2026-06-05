import torch
import torch.nn as nn

class Conv3DAutoencoder(nn.Module):
    def __init__(self, in_channels=1, base_ch=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, base_ch, 3, stride=(1,2,2), padding=1),
            nn.BatchNorm3d(base_ch),
            nn.ReLU(inplace=True),

            nn.Conv3d(base_ch, base_ch*2, 3, stride=(2,2,2), padding=1),
            nn.BatchNorm3d(base_ch*2),
            nn.ReLU(inplace=True),

            nn.Conv3d(base_ch*2, base_ch*4, 3, stride=(2,2,2), padding=1),
            nn.BatchNorm3d(base_ch*4),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(base_ch*4, base_ch*2, 3,
                               stride=(2,2,2),
                               padding=1,
                               output_padding=1),

            nn.BatchNorm3d(base_ch*2),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(base_ch*2, base_ch, 3,
                               stride=(2,2,2),
                               padding=1,
                               output_padding=1),

            nn.BatchNorm3d(base_ch),
            nn.ReLU(inplace=True),

            nn.ConvTranspose3d(
                base_ch,
                in_channels,
                3,
                stride=(1,2,2),
                padding=1,
                output_padding=(0,1,1)
            ),

            nn.Sigmoid()
        )

    def forward(self, x):
        x = x.permute(0,2,1,3,4)
        z = self.encoder(x)
        out = self.decoder(z)
        out = out.permute(0,2,1,3,4)
        return out, z