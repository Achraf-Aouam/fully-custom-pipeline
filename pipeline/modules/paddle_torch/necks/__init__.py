"""OCR neck networks."""

try:
    from .db_fpn import RSEFPN, LKPAN
    from .rnn import (
        SequenceEncoder,
        Im2Seq,
        EncoderWithRNN,
        EncoderWithFC,
        EncoderWithSVTR,
    )
except ImportError:
    from db_fpn import RSEFPN, LKPAN
    from rnn import (
        SequenceEncoder,
        Im2Seq,
        EncoderWithRNN,
        EncoderWithFC,
        EncoderWithSVTR,
    )

__all__ = [
    "RSEFPN",
    "LKPAN",
    "SequenceEncoder",
    "Im2Seq",
    "EncoderWithRNN",
    "EncoderWithFC",
    "EncoderWithSVTR",
]


def build_neck(config):
    """Build neck network from config."""
    neck_name = config.pop("name")

    if neck_name == "RSEFPN":
        return RSEFPN(**config)
    elif neck_name == "LKPAN":
        return LKPAN(**config)
    elif neck_name == "SequenceEncoder":
        return SequenceEncoder(**config)
    else:
        raise NotImplementedError(f"Neck '{neck_name}' is not implemented")
