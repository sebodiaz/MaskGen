"""
MaskGen for nnU-Net v2.

nnU-Net finds this trainer through the `nnUNet_extTrainer` environment variable:

    export nnUNet_extTrainer=/path/to/MaskGen/nnunet_trainers
    nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainerMaskGen

The trainer only changes the network: a frozen, pretrained anatomix feature
extractor computes domain-stable features from the image, these are
concatenated to the image, and whole channels are masked (dropped) during
training before the standard nnU-Net U-Net. Planning, preprocessing,
augmentation, the loss, deep supervision and inference are nnU-Net's own.
Because the feature extractor lives inside the network, `nnUNetv2_predict`
works unchanged.
"""

import importlib.util
import os

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# anatomix architecture (must match the pretrained weights)
ANATOMIX_FEATURE_DIM = 16
ANATOMIX_NUM_DOWNS = 4
ANATOMIX_LAYER_INDEX = 59


def _load_maskgen_network_module():
    """Loads src/network.py from this repository without requiring it on sys.path."""
    path = os.path.join(REPO_ROOT, "src", "network.py")
    spec = importlib.util.spec_from_file_location("maskgen_network", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def anatomix_path() -> str:
    return os.environ.get(
        "MASKGEN_ANATOMIX_PATH", os.path.join(REPO_ROOT, "pretrained", "anatomix.pth")
    )


def build_anatomix() -> nn.Module:
    """Frozen anatomix feature extractor followed by instance normalization."""
    path = anatomix_path()
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"anatomix weights not found at {path}. Download them with\n"
            "  wget -O pretrained/anatomix.pth "
            "https://raw.githubusercontent.com/neel-dey/anatomix/main/model-weights/anatomix.pth\n"
            "or set MASKGEN_ANATOMIX_PATH."
        )
    network = _load_maskgen_network_module()
    unet = network.Unet(
        dimension=3,
        input_nc=1,
        output_nc=ANATOMIX_FEATURE_DIM,
        num_downs=ANATOMIX_NUM_DOWNS,
        ngf=ANATOMIX_FEATURE_DIM,
        layer_index=ANATOMIX_LAYER_INDEX,
        norm="batch",
    )
    unet.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
    extractor = nn.Sequential(unet, nn.InstanceNorm3d(ANATOMIX_FEATURE_DIM))
    extractor.requires_grad_(False)
    return extractor.eval()


class MaskGenNetwork(nn.Module):
    """[image, anatomix(image)] -> channel masking (training only) -> nnU-Net backbone."""

    def __init__(self, backbone: nn.Module, feature_extractor: nn.Module, masking_rate: float):
        super().__init__()
        self.backbone = backbone
        self.feature_extractor = feature_extractor
        self.masking_rate = masking_rate
        self.divisor = 2 ** ANATOMIX_NUM_DOWNS

    @property
    def decoder(self):
        # nnU-Net toggles deep supervision through `network.decoder`
        return self.backbone.decoder

    def train(self, mode: bool = True):
        super().train(mode)
        self.feature_extractor.eval()  # frozen: always use the pretrained BatchNorm statistics
        return self

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        # anatomix expects a single channel scaled to [0, 1]; nnU-Net's inputs are
        # z-scored (MR) or clipped/normalized HU (CT), so rescale each patch first.
        img = x[:, :1].float()
        lo = img.amin(dim=(2, 3, 4), keepdim=True)
        hi = img.amax(dim=(2, 3, 4), keepdim=True)
        img = (img - lo) / (hi - lo + 1e-6)

        # anatomix needs spatial sizes divisible by 2**num_downs; nnU-Net patches may not be
        d, h, w = img.shape[2:]
        pad = [(-s) % self.divisor for s in (d, h, w)]
        if any(pad):
            img = F.pad(img, (0, pad[2], 0, pad[1], 0, pad[0]), mode="replicate")
        feats = self.feature_extractor(img)[:, :, :d, :h, :w]
        return feats.to(x.dtype)

    def forward(self, x: torch.Tensor):
        x = torch.cat([x, self.extract_features(x)], dim=1)
        if self.training and self.masking_rate > 0:
            x = F.dropout3d(x, p=self.masking_rate, training=True)
        return self.backbone(x)


class nnUNetTrainerMaskGen(nnUNetTrainer):
    """nnU-Net trainer with MaskGen (masking rate 0.75, as in the paper)."""

    MASKING_RATE = 0.75

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager,
        configuration_manager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        if len(configuration_manager.patch_size) != 3:
            raise ValueError(
                "nnUNetTrainerMaskGen requires a 3D configuration (3d_fullres, 3d_lowres or "
                "3d_cascade_fullres); the anatomix feature extractor is a 3D network."
            )
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels + ANATOMIX_FEATURE_DIM,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return MaskGenNetwork(backbone, build_anatomix(), cls.MASKING_RATE)


class nnUNetTrainerMaskGen_mr50(nnUNetTrainerMaskGen):
    MASKING_RATE = 0.5


class nnUNetTrainerMaskGen_mr90(nnUNetTrainerMaskGen):
    MASKING_RATE = 0.9


class nnUNetTrainerMaskGen_mr0(nnUNetTrainerMaskGen):
    """Ablation: anatomix features without channel masking."""

    MASKING_RATE = 0.0
