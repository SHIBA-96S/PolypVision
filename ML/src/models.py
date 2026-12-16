import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class AttentionGate(nn.Module):
    """
    Attention Gate for medical image segmentation (Oktay et al., 2018).
    Filters encoder skip features using decoder gating signal.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # Decoder gating transform
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # Encoder skip transform
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # Attention coefficient generator
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # 1. Transform both feature maps
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # 2. Combine them
        combined = self.relu(g1 + x1)
        # 3. Generate attention coefficients
        alpha = self.psi(combined)
        # 4. Multiply attention coefficients with skip features
        return x * alpha

class UNet(nn.Module):
    """
    Standard Baseline U-Net Architecture (Ronneberger et al., 2015).
    Channels: 16 -> 32 -> 64 -> 128 -> Bottleneck: 256
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(32, 64)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(64, 128)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32, 16)
        
        # Final output layer
        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder
        d4 = self.up4(b)
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.dec1(d1)
        
        return self.out_conv(d1)

class AttentionUNet(nn.Module):
    """
    Attention U-Net Architecture.
    Incorporates Attention Gates on skip connections to suppress irrelevant regions
    and highlight salient polyp structures.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        # Encoder
        self.enc1 = DoubleConv(in_channels, 16)
        self.pool1 = nn.MaxPool2d(2)
        
        self.enc2 = DoubleConv(16, 32)
        self.pool2 = nn.MaxPool2d(2)
        
        self.enc3 = DoubleConv(32, 64)
        self.pool3 = nn.MaxPool2d(2)
        
        self.enc4 = DoubleConv(64, 128)
        self.pool4 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)
        
        # Attention Gates
        self.att4 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.up4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(256, 128)
        
        self.att3 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(128, 64)
        
        self.att2 = AttentionGate(F_g=32, F_l=32, F_int=16)
        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32)
        
        self.att1 = AttentionGate(F_g=16, F_l=16, F_int=8)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32, 16)
        
        # Final output layer
        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        
        # Decoder stage 4
        g4 = self.up4(b)
        x4 = self.att4(g=g4, x=e4)
        d4 = torch.cat([x4, g4], dim=1)
        d4 = self.dec4(d4)
        
        # Decoder stage 3
        g3 = self.up3(d4)
        x3 = self.att3(g=g3, x=e3)
        d3 = torch.cat([x3, g3], dim=1)
        d3 = self.dec3(d3)
        
        # Decoder stage 2
        g2 = self.up2(d3)
        x2 = self.att2(g=g2, x=e2)
        d2 = torch.cat([x2, g2], dim=1)
        d2 = self.dec2(d2)
        
        # Decoder stage 1
        g1 = self.up1(d2)
        x1 = self.att1(g=g1, x=e1)
        d1 = torch.cat([x1, g1], dim=1)
        d1 = self.dec1(d1)
        
        return self.out_conv(d1)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    unet = UNet()
    att_unet = AttentionUNet()
    x = torch.randn(2, 3, 128, 128)
    out_u = unet(x)
    out_att = att_unet(x)
    print("UNet parameters:", count_parameters(unet), "Output shape:", out_u.shape)
    print("Attention UNet parameters:", count_parameters(att_unet), "Output shape:", out_att.shape)
