# ultralytics/nn/extra_modules/fsda_fpn.py
import torch
import torch.nn as nn
import torch.fft as fft
from ultralytics.nn.modules.conv import Conv

class DynamicTanh(nn.Module):
    """动态tanh激活，实现自适应调制 - 受CVPR2025 DyT启发"""
    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, channels, 1, 1))
        
    def forward(self, x):
        return torch.tanh(x) * self.weight

class FrequencyDynamicConv(nn.Module):
    """频域动态卷积 - 在频谱上学习调制参数"""
    def __init__(self, channels, kernel_size=3):
        super().__init__()
        self.conv_real = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, groups=channels)
        self.conv_imag = nn.Conv2d(channels, channels, kernel_size, padding=kernel_size//2, groups=channels)
        
    def forward(self, x):
        # x是复数频谱
        real = self.conv_real(x.real)
        imag = self.conv_imag(x.imag)
        return torch.complex(real, imag)

class FSDA(nn.Module):
    """原创频域-空域协同动态特征调制模块"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        # 频域分支
        self.freq_conv = FrequencyDynamicConv(channels)
        self.freq_norm = nn.BatchNorm2d(channels)
        
        # 空域分支
        self.spatial_conv = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.spatial_norm = nn.BatchNorm2d(channels)
        
        # 动态调制
        self.dynamic_tanh = DynamicTanh(channels)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 输出投影
        self.proj = Conv(channels, channels, 1)
        
    def forward(self, x):
        # 频域处理
        freq = fft.rfft2(x, norm='ortho')
        freq = self.freq_conv(freq)
        freq_feat = fft.irfft2(freq, s=x.shape[-2:], norm='ortho')
        freq_feat = self.freq_norm(freq_feat)
        
        # 空域处理
        spatial_feat = self.spatial_conv(x)
        spatial_feat = self.spatial_norm(spatial_feat)
        
        # 动态调制权重生成
        freq_weight = self.dynamic_tanh(self.avg_pool(freq_feat))
        spatial_weight = 1.0 - freq_weight
        
        # 加权融合
        out = freq_weight * freq_feat + spatial_weight * spatial_feat
        
        return self.proj(out)

class FSDA_Block(nn.Module):
    """可嵌入YOLO的FSDA完整块"""
    def __init__(self, c1, c2, n=1):
        super().__init__()
        self.fsda = FSDA(c1)
        self.conv = Conv(c1, c2)
        
    def forward(self, x):
        return self.conv(self.fsda(x) + x)  # 残差连接