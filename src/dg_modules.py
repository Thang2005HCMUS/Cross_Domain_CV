import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Dict, Optional


class FeatMix(nn.Module):
    """
    Trộn thống kê đặc trưng (Feature Statistics Mixing - Slide 32):
    Chuẩn hóa instance và trộn mean (mu), std (sigma) giữa các mẫu trong mini-batch
    theo phân phối Beta(alpha, alpha) để triệt tiêu phong cách/độ tương phản miền.
    """

    def __init__(self, p: float = 0.5, alpha: float = 0.1, eps: float = 1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps
        self.beta_dist = torch.distributions.Beta(alpha, alpha)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.p:
            return x

        B, C, H, W = x.size()
        if B <= 1:
            return x

        # Tính thống kê toàn cục theo kênh (mu, sigma)
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True, unbiased=False)
        sigma = (var + self.eps).sqrt()

        # Chuẩn hóa đặc trưng không gian (giữ nguyên cấu trúc hình học)
        x_norm = (x - mu) / sigma

        # Lấy mẫu hệ số trộn lambda ~ Beta(alpha, alpha)
        lmda = self.beta_dist.sample((B, 1, 1, 1)).to(x.device, dtype=x.dtype)

        # Hoán vị ngẫu nhiên các mẫu trong mini-batch
        perm = torch.randperm(B, device=x.device)
        mu_perm, sigma_perm = mu[perm], sigma[perm]

        # Trộn thống kê: sigma_mix = lambda * sigma(x) + (1 - lambda) * sigma(x')
        mu_mix = lmda * mu + (1.0 - lmda) * mu_perm
        sigma_mix = lmda * sigma + (1.0 - lmda) * sigma_perm

        return x_norm * sigma_mix + mu_mix


class TextureDefectDecoupling(nn.Module):
    """
    Khối TDD - Tách biệt kết cấu và khuyết tật (Slide 32):
    Sử dụng tiên nghiệm cường độ kết cấu từ toán tử gradient Sobel ngang/dọc
    và Laplacian để làm suy giảm vân bề mặt, giữ lại đặc trưng biên vết nứt.
    """

    def __init__(self, in_channels: int = 3):
        super().__init__()
        # Định nghĩa kernel cố định Sobel X, Sobel Y và Laplacian
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)

        # Gom thành 3 bộ lọc hình học cố định
        kernels = torch.cat([sobel_x, sobel_y, laplacian], dim=0)  # [3, 1, 3, 3]
        self.register_buffer("geom_kernels", kernels)

        # Nhánh học trọng số ức chế nhiễu kết cấu (Texture Suppression Gate)
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels + 3, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # Nhánh hợp nhất ảnh gốc với bản đồ đã lọc kết cấu
        self.fuse = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Chuyển sang ảnh xám để trích xuất gradient hình học
        gray = x.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        geom_prior = torch.abs(F.conv2d(gray, self.geom_kernels, padding=1))  # [B, 3, H, W]

        # Tạo mặt nạ ức chế vùng vân nền nhiễu
        suppression_mask = self.gate(torch.cat([x, geom_prior], dim=1))
        decoupled_x = x * suppression_mask

        return self.fuse(torch.cat([x, decoupled_x], dim=1))


class CausalChannelAttention(nn.Module):
    """
    Chú ý kênh nhân quả (Causal Channel Attention - Slide 32):
    Đánh trọng số các kênh đặc trưng mang tính nhân quả với hình thái vết nứt,
    hạn chế tương quan giả với kết cấu nền thông qua thống kê kép (Avg + Max Pool)
    và chuẩn hóa tương phản giữa các kênh.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_ch = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, mid_ch, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_ch, channels, bias=False),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        B, C, _, _ = feat.size()
        avg_pool = feat.mean(dim=[2, 3])
        max_pool = feat.amax(dim=[2, 3])

        # Tổng hợp phản hồi toàn cục và cục bộ (vết nứt mảnh)
        attn = self.mlp(avg_pool) + self.mlp(max_pool)
        # Chuẩn hóa Softmax * C để ép cạnh tranh giữa kênh nhân quả và kênh nhiễu nền
        causal_weights = torch.softmax(attn, dim=1) * C
        return feat * causal_weights.view(B, C, 1, 1)


class DGCrackSegmenter(nn.Module):
    """
    Mô hình tổng hợp toàn bộ kỹ thuật Domain Generalization (Slide 32):
    Input -> TDD (Sobel/Laplacian) -> Encoder + FeatMix -> Causal Channel Attention -> Decoder
    """

    def __init__(
        self,
        arch: str = "segformer",
        encoder_name: str = "mit_b2",
        encoder_weights: Optional[str] = "imagenet",
        use_tdd: bool = True,
        use_featmix: bool = True,
        use_causal: bool = True,
    ):
        super().__init__()
        self.use_tdd = use_tdd
        self.use_featmix = use_featmix
        self.use_causal = use_causal

        if use_tdd:
            self.tdd = TextureDefectDecoupling(in_channels=3)

        if arch == "segformer":
            self.net = smp.Segformer(
                encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=1
            )
        elif arch == "unet":
            self.net = smp.Unet(
                encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=1
            )
        elif arch == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(
                encoder_name=encoder_name, encoder_weights=encoder_weights, in_channels=3, classes=1
            )
        else:
            raise ValueError(f"Chưa hỗ trợ kiến trúc: {arch}")

        # Chèn FeatMix ở các tầng nông/trung gian (nơi chứa nhiều thông tin style/kết cấu nhất)
        if use_featmix:
            self.featmix_layers = nn.ModuleList([FeatMix(p=0.5, alpha=0.1) for _ in range(3)])

        # Chèn Causal Channel Attention vào các tầng đặc trưng sâu của Encoder
        if use_causal:
            enc_channels = self.net.encoder.out_channels
            self.causal_blocks = nn.ModuleList(
                [CausalChannelAttention(ch) if ch > 0 else nn.Identity() for ch in enc_channels]
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # 1. Tách kết cấu bề mặt ở đầu vào (TDD)
        if self.use_tdd:
            x = self.tdd(x)

        # 2. Trích xuất toàn bộ đặc trưng đa tỷ lệ từ Encoder (tương thích mọi backbone SMP)
        features = list(self.net.encoder(x))

        # 3. Áp dụng FeatMix lên các tầng đặc trưng nông/trung gian (index 1, 2, 3)
        if self.use_featmix:
            for idx in [1, 2, 3]:
                if idx < len(features):
                    features[idx] = self.featmix_layers[idx - 1](features[idx])

        # 4. Lọc kênh nhân quả (Causal Channel Attention)
        if self.use_causal:
            features = [block(f) for block, f in zip(self.causal_blocks, features)]

        # 5. Giải mã ra bản đồ vết nứt
        decoder_output = self.net.decoder(features)
        logits = self.net.segmentation_head(decoder_output)
        return {"logits": logits}