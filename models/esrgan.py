import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ResidualDenseBlock(nn.Module):
    """Residual Dense Block for ESRGAN."""
    
    def __init__(self, num_features=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_features, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_features + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_features + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_features + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_features + 4 * num_grow_ch, num_features, 3, 1, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        
        # Local residual learning
        return x5 * 0.2 + x


class RRDB(nn.Module):
    """Residual in Residual Dense Block for ESRGAN."""
    
    def __init__(self, num_features=64, num_grow_ch=32):
        super(RRDB, self).__init__()
        self.RDB1 = ResidualDenseBlock(num_features, num_grow_ch)
        self.RDB2 = ResidualDenseBlock(num_features, num_grow_ch)
        self.RDB3 = ResidualDenseBlock(num_features, num_grow_ch)
    
    def forward(self, x):
        out = self.RDB1(x)
        out = self.RDB2(out)
        out = self.RDB3(out)
        
        # Local residual learning
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """Generator network with RRDB blocks."""
    
    def __init__(self, num_in_ch=1, num_out_ch=1, num_feat=64, num_block=23, 
                 num_grow_ch=32, scale=4):
        super(RRDBNet, self).__init__()
        self.scale = scale
        
        # First convolution
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        
        # RRDB blocks
        self.body = nn.ModuleList()
        for _ in range(num_block):
            self.body.append(RRDB(num_feat, num_grow_ch))
        
        # Fusion
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        
        # Upsampling
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        
        if scale == 8:
            self.conv_up3 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        feat = self.conv_first(x)
        
        # RRDB blocks
        body_feat = feat
        for block in self.body:
            body_feat = block(body_feat)
        
        # Fusion
        body_feat = self.conv_body(body_feat)
        feat = feat + body_feat  # Global residual learning
        
        # Upsampling
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        
        if self.scale == 8:
            feat = self.lrelu(self.conv_up3(F.interpolate(feat, scale_factor=2, mode='nearest')))
        
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        
        return out


class VGGStyleDiscriminator(nn.Module):
    """VGG-style discriminator for ESRGAN."""
    
    def __init__(self, num_in_ch=1, num_feat=64):
        super(VGGStyleDiscriminator, self).__init__()
        
        # Conv layers
        self.conv0_0 = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1, bias=True)
        self.conv0_1 = nn.Conv2d(num_feat, num_feat, 4, 2, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(num_feat, affine=True)
        
        self.conv1_0 = nn.Conv2d(num_feat, num_feat * 2, 3, 1, 1, bias=False)
        self.bn1_0 = nn.BatchNorm2d(num_feat * 2, affine=True)
        self.conv1_1 = nn.Conv2d(num_feat * 2, num_feat * 2, 4, 2, 1, bias=False)
        self.bn1_1 = nn.BatchNorm2d(num_feat * 2, affine=True)
        
        self.conv2_0 = nn.Conv2d(num_feat * 2, num_feat * 4, 3, 1, 1, bias=False)
        self.bn2_0 = nn.BatchNorm2d(num_feat * 4, affine=True)
        self.conv2_1 = nn.Conv2d(num_feat * 4, num_feat * 4, 4, 2, 1, bias=False)
        self.bn2_1 = nn.BatchNorm2d(num_feat * 4, affine=True)
        
        self.conv3_0 = nn.Conv2d(num_feat * 4, num_feat * 8, 3, 1, 1, bias=False)
        self.bn3_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv3_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn3_1 = nn.BatchNorm2d(num_feat * 8, affine=True)
        
        self.conv4_0 = nn.Conv2d(num_feat * 8, num_feat * 8, 3, 1, 1, bias=False)
        self.bn4_0 = nn.BatchNorm2d(num_feat * 8, affine=True)
        self.conv4_1 = nn.Conv2d(num_feat * 8, num_feat * 8, 4, 2, 1, bias=False)
        self.bn4_1 = nn.BatchNorm2d(num_feat * 8, affine=True)
        
        # Final layers
        self.linear1 = nn.Linear(num_feat * 8 * 4 * 4, 100)
        self.linear2 = nn.Linear(100, 1)
        
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, mode='fan_in')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        assert x.size(2) >= 128 and x.size(3) >= 128, \
            f'Input spatial size must be at least 128x128, got {x.size()}'
        
        feat = self.lrelu(self.conv0_0(x))
        feat = self.lrelu(self.bn0_1(self.conv0_1(feat)))  # 64x64
        
        feat = self.lrelu(self.bn1_0(self.conv1_0(feat)))
        feat = self.lrelu(self.bn1_1(self.conv1_1(feat)))  # 32x32
        
        feat = self.lrelu(self.bn2_0(self.conv2_0(feat)))
        feat = self.lrelu(self.bn2_1(self.conv2_1(feat)))  # 16x16
        
        feat = self.lrelu(self.bn3_0(self.conv3_0(feat)))
        feat = self.lrelu(self.bn3_1(self.conv3_1(feat)))  # 8x8
        
        feat = self.lrelu(self.bn4_0(self.conv4_0(feat)))
        feat = self.lrelu(self.bn4_1(self.conv4_1(feat)))  # 4x4
        
        feat = feat.view(feat.size(0), -1)
        feat = self.lrelu(self.linear1(feat))
        out = self.linear2(feat)
        
        return out


class ESRGAN:
    """Complete ESRGAN model with generator and discriminator."""
    
    def __init__(self, num_in_ch=1, num_out_ch=1, scale=4, num_feat=64, 
                 num_block=23, num_grow_ch=32):
        self.generator = RRDBNet(
            num_in_ch=num_in_ch,
            num_out_ch=num_out_ch,
            num_feat=num_feat,
            num_block=num_block,
            num_grow_ch=num_grow_ch,
            scale=scale
        )
        
        self.discriminator = VGGStyleDiscriminator(
            num_in_ch=num_out_ch,
            num_feat=num_feat
        )
    
    def get_generator(self):
        return self.generator
    
    def get_discriminator(self):
        return self.discriminator


def create_esrgan_model(scale=4, num_feat=64, num_block=23, pretrained_path=None):
    """Create ESRGAN model."""
    model = ESRGAN(
        num_in_ch=1,
        num_out_ch=1,
        scale=scale,
        num_feat=num_feat,
        num_block=num_block
    )
    
    generator = model.get_generator()
    discriminator = model.get_discriminator()
    
    if pretrained_path:
        # Load pretrained weights
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        if 'generator' in checkpoint:
            generator.load_state_dict(checkpoint['generator'])
        if 'discriminator' in checkpoint:
            discriminator.load_state_dict(checkpoint['discriminator'])
    
    return generator, discriminator


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    generator, discriminator = create_esrgan_model(scale=4)
    generator.to(device)
    discriminator.to(device)
    
    # Test with dummy input
    lr_input = torch.randn(1, 1, 32, 32).to(device)  # Low-res input
    hr_fake = generator(lr_input)
    print(f"LR input shape: {lr_input.shape}")
    print(f"HR output shape: {hr_fake.shape}")
    
    # Test discriminator
    hr_real = torch.randn(1, 1, 128, 128).to(device)  # High-res ground truth
    d_real = discriminator(hr_real)
    d_fake = discriminator(hr_fake.detach())
    print(f"Discriminator real output: {d_real.shape}")
    print(f"Discriminator fake output: {d_fake.shape}")
    
    print("ESRGAN model created successfully!")