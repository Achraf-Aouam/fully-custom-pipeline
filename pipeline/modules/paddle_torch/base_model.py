"""Base model architecture builder for OCR."""

import copy
from torch import nn

# Handle both package and script imports
try:
    from .backbones import build_backbone
    from .necks import build_neck
    from .heads import build_head
except ImportError:
    from backbones import build_backbone
    from necks import build_neck
    from heads import build_head


class BaseModel(nn.Module):
    """
    Base OCR model that dynamically builds architecture from config.
    Architecture: Backbone → Neck → Head
    """

    def __init__(self, config, **kwargs):
        super(BaseModel, self).__init__()

        # Make a copy to avoid modifying original config
        config = copy.deepcopy(config)

        in_channels = config.get("in_channels", 3)
        model_type = config.get("model_type", "det")

        # Build backbone (required for detection, recognition)
        if "Backbone" not in config or config["Backbone"] is None:
            self.use_backbone = False
        else:
            self.use_backbone = True
            config["Backbone"]["in_channels"] = in_channels
            self.backbone = build_backbone(config["Backbone"], model_type)
            in_channels = self.backbone.out_channels

        # Build neck (FPN for detection, RNN for recognition)
        if "Neck" not in config or config["Neck"] is None:
            self.use_neck = False
        else:
            self.use_neck = True
            config["Neck"]["in_channels"] = in_channels
            self.neck = build_neck(config["Neck"])
            in_channels = self.neck.out_channels

        # Build head (task-specific output layers)
        if "Head" not in config or config["Head"] is None:
            self.use_head = False
        else:
            self.use_head = True
            config["Head"]["in_channels"] = in_channels
            self.head = build_head(config["Head"], **kwargs)

        self.return_all_feats = config.get("return_all_feats", False)
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Output from the head (format depends on task)
        """
        y = dict()

        if self.use_backbone:
            x = self.backbone(x)
        if isinstance(x, dict):
            y.update(x)
        else:
            y["backbone_out"] = x
        final_name = "backbone_out"

        if self.use_neck:
            x = self.neck(x)
            if isinstance(x, dict):
                y.update(x)
            else:
                y["neck_out"] = x
            final_name = "neck_out"

        if self.use_head:
            x = self.head(x)

        # For multi-head, save CTC neck output
        if isinstance(x, dict) and "ctc_neck" in x.keys():
            y["neck_out"] = x["ctc_neck"]
            y["head_out"] = x
        elif isinstance(x, dict):
            y.update(x)
        else:
            y["head_out"] = x

        if self.return_all_feats:
            if self.training:
                return y
            elif isinstance(x, dict):
                return x
            else:
                return {final_name: x}
        else:
            return x
