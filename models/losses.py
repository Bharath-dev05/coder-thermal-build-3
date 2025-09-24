import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pytorch_msssim import ssim, ms_ssim
import lpips


class PerceptualLoss(nn.Module):
    """Perceptual loss using VGG features."""
    
    def __init__(self, layer_weights=None, use_gpu=True):
        super(PerceptualLoss, self).__init__()
        
        if layer_weights is None:
            layer_weights = [1.0, 1.0, 1.0, 1.0, 1.0]
        
        self.layer_weights = layer_weights
        
        # Load pre-trained VGG19
        vgg = models.vgg19(pretrained=True)
        self.vgg_features = vgg.features
        
        # Freeze VGG parameters
        for param in self.vgg_features.parameters():
            param.requires_grad = False
        
        # Feature extraction points (after ReLU)
        self.feature_layers = [1, 6, 11, 20, 29]  # conv1_2, conv2_2, conv3_2, conv4_2, conv5_2
        
        if use_gpu:
            self.vgg_features = self.vgg_features.cuda()
    
    def extract_features(self, x):
        """Extract VGG features at specified layers."""
        # Convert grayscale to RGB by repeating channels
        if x.size(1) == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Normalize for VGG (ImageNet statistics)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(x.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(x.device)
        x = (x - mean) / std
        
        features = []
        for i, layer in enumerate(self.vgg_features):
            x = layer(x)
            if i in self.feature_layers:
                features.append(x)
        
        return features
    
    def forward(self, pred, target):
        """Compute perceptual loss."""
        pred_features = self.extract_features(pred)
        target_features = self.extract_features(target)
        
        loss = 0
        for i, (pred_feat, target_feat) in enumerate(zip(pred_features, target_features)):
            loss += self.layer_weights[i] * F.mse_loss(pred_feat, target_feat)
        
        return loss


class GANLoss(nn.Module):
    """GAN loss for adversarial training."""
    
    def __init__(self, gan_type='vanilla', real_label_val=1.0, fake_label_val=0.0):
        super(GANLoss, self).__init__()
        self.gan_type = gan_type.lower()
        self.real_label_val = real_label_val
        self.fake_label_val = fake_label_val
        
        if self.gan_type == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif self.gan_type == 'lsgan':
            self.loss = nn.MSELoss()
        elif self.gan_type == 'wgan':
            self.loss = self._wgan_loss
        else:
            raise NotImplementedError(f'GAN type {gan_type} is not implemented.')
    
    def _wgan_loss(self, input, target):
        """WGAN loss."""
        return -torch.mean(input) if target else torch.mean(input)
    
    def get_target_label(self, input, target_is_real):
        """Get target label for GAN loss."""
        if self.gan_type == 'wgan':
            return target_is_real
        
        target_val = self.real_label_val if target_is_real else self.fake_label_val
        return torch.full_like(input, target_val)
    
    def forward(self, input, target_is_real, is_disc=None):
        """Compute GAN loss."""
        target_label = self.get_target_label(input, target_is_real)
        
        if self.gan_type == 'wgan':
            loss = self.loss(input, target_label)
        else:
            loss = self.loss(input, target_label)
        
        return loss


class LPIPSLoss(nn.Module):
    """LPIPS perceptual loss."""
    
    def __init__(self, net='alex', use_gpu=True):
        super(LPIPSLoss, self).__init__()
        self.lpips = lpips.LPIPS(net=net)
        
        if use_gpu:
            self.lpips = self.lpips.cuda()
    
    def forward(self, pred, target):
        """Compute LPIPS loss."""
        # Convert grayscale to RGB by repeating channels
        if pred.size(1) == 1:
            pred = pred.repeat(1, 3, 1, 1)
        if target.size(1) == 1:
            target = target.repeat(1, 3, 1, 1)
        
        # LPIPS expects values in [-1, 1]
        pred = pred * 2 - 1
        target = target * 2 - 1
        
        return self.lpips(pred, target).mean()


class SSIMLoss(nn.Module):
    """SSIM loss."""
    
    def __init__(self, data_range=1.0, size_average=True):
        super(SSIMLoss, self).__init__()
        self.data_range = data_range
        self.size_average = size_average
    
    def forward(self, pred, target):
        """Compute SSIM loss."""
        ssim_val = ssim(pred, target, data_range=self.data_range, size_average=self.size_average)
        return 1 - ssim_val


class MSSSIMLoss(nn.Module):
    """Multi-Scale SSIM loss."""
    
    def __init__(self, data_range=1.0, size_average=True):
        super(MSSSIMLoss, self).__init__()
        self.data_range = data_range
        self.size_average = size_average
    
    def forward(self, pred, target):
        """Compute MS-SSIM loss."""
        ms_ssim_val = ms_ssim(pred, target, data_range=self.data_range, size_average=self.size_average)
        return 1 - ms_ssim_val


class CombinedLoss(nn.Module):
    """Combined loss for ESRGAN training."""
    
    def __init__(self, 
                 pixel_weight=1.0,
                 perceptual_weight=1.0,
                 ssim_weight=0.5,
                 lpips_weight=0.1,
                 adversarial_weight=0.005,
                 gan_type='vanilla'):
        super(CombinedLoss, self).__init__()
        
        self.pixel_weight = pixel_weight
        self.perceptual_weight = perceptual_weight
        self.ssim_weight = ssim_weight
        self.lpips_weight = lpips_weight
        self.adversarial_weight = adversarial_weight
        
        # Loss functions
        self.pixel_loss = nn.L1Loss()
        self.perceptual_loss = PerceptualLoss()
        self.ssim_loss = SSIMLoss()
        self.lpips_loss = LPIPSLoss()
        self.gan_loss = GANLoss(gan_type=gan_type)
    
    def forward(self, pred, target, discriminator=None):
        """Compute combined loss."""
        losses = {}
        total_loss = 0
        
        # Pixel loss (L1)
        if self.pixel_weight > 0:
            pixel_loss = self.pixel_loss(pred, target)
            losses['pixel'] = pixel_loss
            total_loss += self.pixel_weight * pixel_loss
        
        # Perceptual loss
        if self.perceptual_weight > 0:
            perceptual_loss = self.perceptual_loss(pred, target)
            losses['perceptual'] = perceptual_loss
            total_loss += self.perceptual_weight * perceptual_loss
        
        # SSIM loss
        if self.ssim_weight > 0:
            ssim_loss = self.ssim_loss(pred, target)
            losses['ssim'] = ssim_loss
            total_loss += self.ssim_weight * ssim_loss
        
        # LPIPS loss
        if self.lpips_weight > 0:
            lpips_loss = self.lpips_loss(pred, target)
            losses['lpips'] = lpips_loss
            total_loss += self.lpips_weight * lpips_loss
        
        # Adversarial loss
        if self.adversarial_weight > 0 and discriminator is not None:
            d_pred = discriminator(pred)
            adversarial_loss = self.gan_loss(d_pred, True)
            losses['adversarial'] = adversarial_loss
            total_loss += self.adversarial_weight * adversarial_loss
        
        losses['total'] = total_loss
        return losses


class DiscriminatorLoss(nn.Module):
    """Discriminator loss for ESRGAN."""
    
    def __init__(self, gan_type='vanilla'):
        super(DiscriminatorLoss, self).__init__()
        self.gan_loss = GANLoss(gan_type=gan_type)
    
    def forward(self, d_real, d_fake):
        """Compute discriminator loss."""
        # Real loss
        real_loss = self.gan_loss(d_real, True)
        
        # Fake loss
        fake_loss = self.gan_loss(d_fake, False)
        
        # Total discriminator loss
        total_loss = (real_loss + fake_loss) * 0.5
        
        return {
            'real': real_loss,
            'fake': fake_loss,
            'total': total_loss
        }


class GradientPenalty(nn.Module):
    """Gradient penalty for WGAN-GP."""
    
    def __init__(self, lambda_gp=10.0):
        super(GradientPenalty, self).__init__()
        self.lambda_gp = lambda_gp
    
    def forward(self, discriminator, real_samples, fake_samples, device):
        """Compute gradient penalty."""
        alpha = torch.rand(real_samples.size(0), 1, 1, 1).to(device)
        
        # Get interpolated samples
        interpolates = (alpha * real_samples + (1 - alpha) * fake_samples).requires_grad_(True)
        
        # Get discriminator output for interpolated samples
        d_interpolates = discriminator(interpolates)
        
        # Compute gradients
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=torch.ones_like(d_interpolates),
            create_graph=True,
            retain_graph=True,
            only_inputs=True
        )[0]
        
        # Compute gradient penalty
        gradients = gradients.view(gradients.size(0), -1)
        gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
        
        return self.lambda_gp * gradient_penalty


def create_loss_functions(loss_config=None):
    """Create loss functions for training."""
    if loss_config is None:
        loss_config = {
            'pixel_weight': 1.0,
            'perceptual_weight': 1.0,
            'ssim_weight': 0.5,
            'lpips_weight': 0.1,
            'adversarial_weight': 0.005,
            'gan_type': 'vanilla'
        }
    
    generator_loss = CombinedLoss(**loss_config)
    discriminator_loss = DiscriminatorLoss(gan_type=loss_config['gan_type'])
    
    return generator_loss, discriminator_loss


if __name__ == "__main__":
    # Test loss functions
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    pred = torch.randn(2, 1, 128, 128).to(device)
    target = torch.randn(2, 1, 128, 128).to(device)
    
    # Test individual losses
    pixel_loss = nn.L1Loss()
    perceptual_loss = PerceptualLoss()
    ssim_loss = SSIMLoss()
    
    print(f"Pixel loss: {pixel_loss(pred, target).item():.4f}")
    print(f"Perceptual loss: {perceptual_loss(pred, target).item():.4f}")
    print(f"SSIM loss: {ssim_loss(pred, target).item():.4f}")
    
    # Test combined loss
    combined_loss = CombinedLoss()
    losses = combined_loss(pred, target)
    print(f"Combined loss: {losses['total'].item():.4f}")
    
    print("Loss functions created successfully!")