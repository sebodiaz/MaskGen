import argparse
import json
import os

import monai
import torch

try:
    import wandb
    wandb_available = True
except ImportError:
    wandb_available = False


REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Per-dataset settings used in the paper. Explicit command-line flags
# (--spacing, --crop_size, --class_mapping) always take precedence.
DATASET_PRESETS = {
    "brats": {
        "spacing": [1.0, 1.0, 1.0],
        "crop_size": [128, 128, 128],
        "class_mapping": {
            "background": 0,
            "edema": 1,
            "non-enhancing tumor": 2,
            "enhancing tumor": 3,
        },
    },
    "amos": {
        "spacing": [1.0, 1.0, 1.5],
        "crop_size": [192, 192, 128],
        "class_mapping": {
            "background": 0,
            "spleen": 1,
            "right kidney": 2,
            "left kidney": 3,
            "gallbladder": 4,
            "esophagus": 5,
            "liver": 6,
            "stomach": 7,
            "aorta": 8,
            "post cava": 9,
            "pancreas": 10,
            "right adrenal gland": 11,
            "left adrenal gland": 12,
            "duodenum": 13,
            "bladder": 14,
            "prostate/uterus": 15,
        },
    },
    "hvsmr": {
        "spacing": [0.77, 0.72, 0.72],
        "crop_size": [128, 160, 128],
        "class_mapping": {
            "background": 0,
            "left ventricle": 1,
            "right ventricle": 2,
            "left atrium": 3,
            "right atrium": 4,
            "aorta": 5,
            "pulmonary artery": 6,
            "superior vena cava": 7,
            "inferior vena cava": 8,
        },
    },
    "cow": {
        "spacing": [0.3, 0.3, 0.6],
        "crop_size": [192, 160, 128],
        "class_mapping": {
            "background": 0,
            "basilar artery": 1,
            "right PCA": 2,
            "left PCA": 3,
            "right ICA": 4,
            "right MCA": 5,
            "left ICA": 6,
            "left MCA": 7,
            "right PcomA": 8,
            "left PcomA": 9,
            "Acom": 10,
            "right ACA": 11,
            "left ACA": 12,
            "3rd A2": 13,
        },
    },
    "prostate": {
        "spacing": [0.51, 0.52, 0.125],
        "crop_size": [256, 256, 64],
        "class_mapping": {"background": 0, "prostate": 1},
    },
    "pancreas": {
        "spacing": [1.09, 1.09, 4.4],
        "crop_size": [256, 256, 64],
        "class_mapping": {"background": 0, "pancreas": 1},
    },
}

METHODS = ["erm", "maskgen"]

# Arguments that describe this machine / invocation rather than the experiment.
# They are never overwritten by the values stored in a checkpoint on --resume.
RUNTIME_ARGS = {
    "device",
    "resume",
    "save_dir",
    "output_dir",
    "data_dir",
    "split_csv",
    "anatomix_path",
    "num_workers",
    "compile",
    "no_wandb",
    "use_wandb",
    "wandb_project",
    "wandb_entity",
    "run_id",
}


def resolve_device(device: str) -> str:
    """Turns `auto` into the best available device (cuda > mps > cpu)."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_class_mapping(value: str) -> dict:
    """Parses --class_mapping, given either as a JSON string or a path to a JSON file."""
    if os.path.isfile(value):
        with open(value) as f:
            return json.load(f)
    try:
        return json.loads(value)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"--class_mapping must be a JSON string or a path to a JSON file, got {value!r}"
        ) from e


def class_mapping_from_dataset_json(data_dir: str):
    """Reads the `labels` entry of an nnUNet-style dataset.json, if present."""
    path = os.path.join(data_dir, "dataset.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        labels = json.load(f).get("labels")
    if not labels:
        return None
    if not all(isinstance(v, int) for v in labels.values()):
        raise ValueError(
            f"{path} uses region-based labels, which are not supported. "
            "Pass --class_mapping with one integer label per class instead."
        )
    return labels


class Options:
    def __init__(self):
        self.parser = argparse.ArgumentParser(
            description="MaskGen: 3D U-Net training for medical image segmentation"
        )
        self._add_all_arguments()

    def _add_all_arguments(self):
        """Add all arguments to parser at initialization"""
        self._add_architecture_args()
        self._add_dataset_args()
        self._add_training_args()
        self._add_optimizer_args()
        self._add_device_args()
        self._add_augmentation_args()
        self._add_misc_args()
        self._add_wandb_args()
        self._anatomix_options()
        self._set_torch_backend_options()

    def _add_misc_args(self):
        self.parser.add_argument("--seed", type=int, default=42, help="Random seed")
        self.parser.add_argument(
            "--run_name", type=str, default=None,
            help="Name of the run; outputs go to <save_dir>/<run_name>.",
        )
        self.parser.add_argument(
            "--parse_run_name", action="store_true",
            help="Read method, dataset, masking rate and seed from a run name of the form "
                 "<method>_<dataset>[_mr<rate>][_seed<seed>], e.g. maskgen_amos_mr75_seed1. "
                 "Off by default.",
        )
        self.parser.add_argument(
            "--save_dir", type=str, default=os.path.join(REPO_ROOT, "runs"),
            help="Directory to save models and logs (default: ./runs in the repository).",
        )
        self.parser.add_argument(
            "--resume", action="store_true",
            help="Resume training from <save_dir>/<run_name>/latest.pth",
        )

    def _add_architecture_args(self):
        self.parser.add_argument("--dimension", type=int, default=3, choices=[2, 3])
        self.parser.add_argument("--in_channels", type=int, default=1)
        self.parser.add_argument("--base_filters", type=int, default=20)
        self.parser.add_argument("--num_levels", type=int, default=5)

    def _add_dataset_args(self):
        self.parser.add_argument(
            "--dataset", type=str, default="custom",
            choices=[*DATASET_PRESETS, "custom"],
            help="One of the paper's datasets (sets spacing, crop size and classes), "
                 "or `custom` for your own data.",
        )
        self.parser.add_argument(
            "--data_dir", type=str, default=None,
            help="Path to a dataset in nnUNet-style format (imagesTr/, labelsTr/, and "
                 "optionally imagesVal/, labelsVal/, imagesTs/, labelsTs/, dataset.json).",
        )
        self.parser.add_argument(
            "--split_csv", type=str, default=None,
            help="CSV with columns `image`, `label`, `split` (train, val or test) that "
                 "defines the splits explicitly. Requires --data_dir for resampled files.",
        )
        self.parser.add_argument(
            "--val_fraction", type=float, default=0.2,
            help="Fraction of imagesTr/ held out for validation when there is no imagesVal/.",
        )
        self.parser.add_argument(
            "--class_mapping", type=str, default=None,
            help='Classes as a JSON string or JSON file, e.g. \'{"background": 0, "tumor": 1}\'. '
                 "Defaults to the dataset preset, then to `labels` in <data_dir>/dataset.json.",
        )
        self.parser.add_argument("--batch_size", type=int, default=4)
        self.parser.add_argument(
            "--spacing", type=float, nargs=3, default=None,
            help="Target spacing for resampling (default: dataset preset, else 1 1 1).",
        )
        self.parser.add_argument("--cache_rate", type=float, default=1.0)
        self.parser.add_argument(
            "--num_workers", type=int, default=None,
            help="Dataloader workers (default: min(12, number of CPUs)).",
        )

    def _add_training_args(self):
        self.parser.add_argument(
            "--crop_size", type=int, nargs=3, default=None,
            help="Training patch size (default: dataset preset, else 128 128 128).",
        )
        self.parser.add_argument("--max_steps", type=int, default=250_000)
        self.parser.add_argument("--eval_interval", type=int, default=1_000)
        self.parser.add_argument("--method", type=str, default="erm", choices=METHODS)
        self.parser.add_argument("--masking_rate", type=float, default=0.75)
        self.parser.add_argument(
            "--num_subjects", type=int, default=None,
            help="If set, use only N training subjects (for few-shot experiments).",
        )

    def _add_optimizer_args(self):
        self.parser.add_argument("--weight_decay", type=float, default=1e-5)
        self.parser.add_argument("--lr", type=float, default=2e-4)

    def _add_device_args(self):
        self.parser.add_argument(
            "--device", type=str, default="auto",
            help="`auto` (cuda, then mps, then cpu), or an explicit device like cuda:1.",
        )
        self.parser.add_argument(
            "--compile", action=argparse.BooleanOptionalAction, default=None,
            help="Use torch.compile (default: on for CUDA, off otherwise).",
        )

    def _add_augmentation_args(self):
        self.parser.add_argument("--aug", type=float, default=0.33, help="Probability of applying each augmentation")

    def _add_wandb_args(self):
        self.parser.add_argument(
            "--no_wandb", action="store_true",
            help="Disable Weights & Biases logging even if wandb is installed.",
        )
        self.parser.add_argument("--wandb_project", type=str, default="maskgen")
        self.parser.add_argument("--wandb_entity", type=str, default=None)

    def _anatomix_options(self):
        self.parser.add_argument(
            "--anatomix_path", type=str,
            default=os.path.join(REPO_ROOT, "pretrained", "anatomix.pth"),
            help="Path to the pretrained anatomix weights.",
        )
        self.parser.add_argument("--layer_index", type=int, default=59)
        self.parser.add_argument("--feature_dim", type=int, default=16)
        self.parser.add_argument("--norm_type", type=str, default="batch")

    def _set_seed(self, seed: int):
        monai.utils.set_determinism(seed=seed)

    def _set_torch_backend_options(self):
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def _apply_method_overrides(self, args):
        if args.method == "maskgen":
            # image channel + anatomix feature channels
            args.in_channels = 1 + args.feature_dim
        return args

    def _apply_dataset_settings(self, args):
        """Fills spacing, crop size and classes from flags, the preset, or dataset.json."""
        preset = DATASET_PRESETS.get(args.dataset, {})
        if args.spacing is None:
            args.spacing = preset.get("spacing", [1.0, 1.0, 1.0])
        if args.crop_size is None:
            args.crop_size = preset.get("crop_size", [128, 128, 128])

        mapping = args.class_mapping
        if isinstance(mapping, str):
            mapping = load_class_mapping(mapping)
        if mapping is None:
            mapping = preset.get("class_mapping")
        if mapping is None and args.data_dir is not None:
            mapping = class_mapping_from_dataset_json(args.data_dir)
        if mapping is None:
            raise ValueError(
                "No classes defined. Pass --class_mapping, add a `labels` entry to "
                "<data_dir>/dataset.json, or choose one of the paper datasets with --dataset."
            )

        mapping = {str(k): int(v) for k, v in mapping.items()}
        if sorted(mapping.values()) != list(range(len(mapping))):
            raise ValueError(
                f"Class labels must be the integers 0..N-1 with 0 as background, got {mapping}"
            )
        args.class_mapping = mapping
        args.num_classes = len(mapping)
        args.out_channels = len(mapping)
        return args

    def _load_checkpoint(self, args):
        latest_checkpoint = os.path.join(args.output_dir, "latest.pth")
        if os.path.exists(latest_checkpoint):
            checkpoint = torch.load(latest_checkpoint, map_location="cpu")
            print(f"Resuming training from {latest_checkpoint} at step {checkpoint.get('step', 0)}")
            return checkpoint
        print(f"No checkpoint found at {latest_checkpoint}, starting fresh.")
        return None

    def _wandb_init(self, args, run_id=None):
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.run_name,
            config=vars(args),
            id=run_id,
            resume="allow" if run_id else None,
            group=args.dataset,
        )
        args.run_id = wandb.run.id

    def _parse_run_name(self, args):
        """
        Reads settings from run names of the form [method]_[dataset]_[optional tags]_seed[seed];
        e.g. a MaskGen model on AMOS with masking rate 0.75 and seed 1234 is
        "maskgen_amos_mr75_seed1234". Only used with --parse_run_name.
        """
        if not args.run_name:
            return args
        parts = args.run_name.split("_")
        if parts[0] in METHODS:
            args.method = parts[0]
        if len(parts) > 1 and parts[1] in DATASET_PRESETS:
            args.dataset = parts[1]
        for part in parts[2:]:
            try:
                if part.startswith("mr"):
                    args.masking_rate = int(part[2:]) / 100.0
                elif part.startswith("seed"):
                    args.seed = int(part[4:])
            except ValueError:
                pass
        return args

    def parse(self, argv=None):
        """Parse args and optionally resume checkpoint/W&B"""
        args = self.parser.parse_args(argv)
        if args.parse_run_name:
            args = self._parse_run_name(args)
        args.output_dir = os.path.join(args.save_dir, args.run_name or "default_run")

        run_id = None
        if args.resume:
            checkpoint = self._load_checkpoint(args)
            if checkpoint:
                for k, v in (checkpoint.get("args") or {}).items():
                    if k not in RUNTIME_ARGS:
                        setattr(args, k, v)
                run_id = checkpoint.get("wandb_run_id", None)
                print(f"Resuming with wandb_run_id: {run_id}")

        args = self._apply_dataset_settings(args)
        args = self._apply_method_overrides(args)

        args.device = resolve_device(args.device)
        if args.compile is None:
            args.compile = args.device.startswith("cuda")
        if args.num_workers is None:
            args.num_workers = min(12, os.cpu_count() or 1)

        self._set_seed(args.seed)
        os.makedirs(args.output_dir, exist_ok=True)

        args.use_wandb = wandb_available and not args.no_wandb and args.run_name != "tmp"
        args.run_id = None
        if args.use_wandb:
            self._wandb_init(args, run_id=run_id)

        print("\n" + "=" * 30)
        print("Parsed Arguments:")
        for arg in vars(args):
            print(f"  {arg}: {getattr(args, arg)}")
        print("=" * 30 + "\n")

        return args


if __name__ == "__main__":
    opts = Options()
    args = opts.parse()
