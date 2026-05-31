"""OCR head networks."""

try:
    from .det_db_head import DBHead, PFHeadLocal
    from .rec_multi_head import MultiHead
    from .rec_ctc_head import CTCHead
except ImportError:
    from det_db_head import DBHead, PFHeadLocal
    from rec_multi_head import MultiHead
    from rec_ctc_head import CTCHead

__all__ = ["DBHead", "PFHeadLocal", "MultiHead", "CTCHead"]


def build_head(config, **kwargs):
    """Build head network from config."""
    head_name = config.pop("name")

    if head_name == "DBHead":
        return DBHead(**config, **kwargs)
    elif head_name == "PFHeadLocal":
        return PFHeadLocal(**config, **kwargs)
    elif head_name == "MultiHead":
        return MultiHead(**config, **kwargs)
    elif head_name == "CTCHead":
        return CTCHead(**config, **kwargs)
    else:
        raise NotImplementedError(f"Head '{head_name}' is not implemented")
