import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from typing import Dict, Tuple, Optional
from dg_modules import DGCrackSegmenter

class CrackCrossDomainModel(nn.Module):
    """
    Wrapper thống nhất cho các kiến trúc Segmentation (CNN & Transformer)
    phục vụ bài toán Cross-Domain Crack Segmentation.
    
    Hỗ trợ trả về:
      - logits: Bản đồ dự đoán vết nứt [B, 1, H, W]
      - features: Các tầng đặc trưng từ Encoder [f1, f2, f3, f4, f5] để dùng cho
                  Adversarial Adaptation hoặc Feature Alignment (MMD, CORAL...).
    """

    SUPPORTED_ARCHS = ["unet", "deeplabv3plus", "segformer", "fpn"]

    def __init__(
        self,
        arch: str = "segformer",
        encoder_name: str = "mit_b2",
        encoder_weights: Optional[str] = "imagenet",
        in_channels: int = 3,
        classes: int = 1,
    ):
        super().__init__()
        self.arch = arch.lower()
        self.encoder_name = encoder_name

        if self.arch == "unet":
            self.net = smp.Unet(
                encoder_name=encoder_name,       # Gợi ý: "resnet34", "resnet50", "efficientnet-b3"
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
            )
        elif self.arch == "deeplabv3plus":
            self.net = smp.DeepLabV3Plus(
                encoder_name=encoder_name,       # Gợi ý: "resnet50", "mobilenet_v2"
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
            )
        elif self.arch == "segformer":
            # SegFormer (Mix Vision Transformer - MiT) rất mạnh cho Cross-Domain
            self.net = smp.Segformer(
                encoder_name=encoder_name,       # Gợi ý: "mit_b0", "mit_b2", "mit_b3"
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
            )
        elif self.arch == "fpn":
            self.net = smp.FPN(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=classes,
            )
        else:
            raise ValueError(
                f"Kiến trúc '{arch}' chưa hỗ trợ. Chọn trong: {self.SUPPORTED_ARCHS}"
            )

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: Ảnh đầu vào [B, 3, H, W]
            return_features: True nếu cần lấy đặc trưng Encoder cho thuật toán DA
        """
        # 1. Trích xuất đặc trưng đa tỷ lệ từ Encoder
        features = self.net.encoder(x)

        # 2. Đưa qua Decoder & Segmentation Head
        decoder_output = self.net.decoder(features)
        logits = self.net.segmentation_head(decoder_output)

        if return_features:
            return {
                "logits": logits,
                "features": features,        # List tensor từ nông đến sâu
                "bottleneck": features[-1],  # Đặc trưng tầng sâu nhất [B, C, H/32, W/32]
            }

        return {"logits": logits}


class OutputSpaceDiscriminator(nn.Module):
    """
    Mạng Discriminator chuẩn (theo paper AdaptSegNet / Advent) dùng cho nhánh
    Adversarial Domain Adaptation: phân biệt bản đồ xác suất của Source vs Target.
    """

    def __init__(self, num_classes: int = 1, ndf: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(num_classes, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf, ndf * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 2, ndf * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 4, ndf * 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Đầu vào x thường là sigmoid(logits) hoặc entropy map [B, 1, H, W]
        return self.net(x)


def build_model(model_name: str, pretrained: bool = True) -> CrackCrossDomainModel:
    """
    Hàm factory khởi tạo nhanh các cấu hình model tiêu chuẩn cho Survey.
    """
    weights = "imagenet" if pretrained else None
    if model_name == "dg_segformer_b2_full":
        return DGCrackSegmenter("segformer", "mit_b2", weights, use_tdd=True, use_featmix=True, use_causal=True)
    elif model_name == "dg_segformer_b2_featmix":
        return DGCrackSegmenter("segformer", "mit_b2", weights, use_tdd=False, use_featmix=True, use_causal=False)
    elif model_name == "dg_segformer_b2_tdd":
        return DGCrackSegmenter("segformer", "mit_b2", weights, use_tdd=True, use_featmix=False, use_causal=False)
    elif model_name == "dg_unet_res34_full":
        return DGCrackSegmenter("unet", "resnet34", weights, use_tdd=True, use_featmix=True, use_causal=True)
    presets = {
        # Nhóm CNN thuần (Baseline cổ điển)
        "unet_resnet34": ("unet", "resnet34"),
        "unet_resnet50": ("unet", "resnet50"),
        "deeplabv3p_resnet50": ("deeplabv3plus", "resnet50"),
        
        # Nhóm Vision Transformer (SOTA cho Cross-Domain)
        "segformer_b0": ("segformer", "mit_b0"),  # Nhẹ, chạy test cực nhanh
        "segformer_b2": ("segformer", "mit_b2"),  # Cân bằng tốt nhất giữa tốc độ & độ chính xác
    }

    if model_name not in presets:
        raise ValueError(f"Model '{model_name}' không có trong preset: {list(presets.keys())}")

    arch, encoder = presets[model_name]
    return CrackCrossDomainModel(arch=arch, encoder_name=encoder, encoder_weights=weights)


# --- Kiểm tra nhanh kích thước tensor đầu vào/đầu ra ---
if __name__ == "__main__":
    dummy_img = torch.randn(2, 3, 512, 512)

    for name in ["unet_resnet34", "deeplabv3p_resnet50", "segformer_b2"]:
        model = build_model(name, pretrained=False)
        out = model(dummy_img, return_features=True)
        print(
            f"[{name:<20}] Logits: {tuple(out['logits'].shape)} | "
            f"Bottleneck: {tuple(out['bottleneck'].shape)}"
        )

    disc = OutputSpaceDiscriminator(num_classes=1)
    d_out = disc(torch.sigmoid(out["logits"]))
    print(f"[Discriminator       ] Patch Output: {tuple(d_out.shape)}")