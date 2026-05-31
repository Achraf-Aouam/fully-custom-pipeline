"""
Pipeline processing stages.

Heavy stages are imported lazily so lightweight entry points can use
`pipeline.stages.key_info_extractor` without importing the whole runtime graph.
"""

from importlib import import_module


__all__ = [
    "LayoutPostprocessor",
    "LayoutRelabeler",
    "ReadingOrderProcessor",
    "MarkdownGenerator",
    "KeyInfoExtractor",
    "TableRecognitionManager",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    module_name = {
        "LayoutPostprocessor": "pipeline.stages.layout_postprocessor",
        "LayoutRelabeler": "pipeline.stages.layout_relabeler",
        "ReadingOrderProcessor": "pipeline.stages.reading_order",
        "MarkdownGenerator": "pipeline.stages.markdown_generator",
        "KeyInfoExtractor": "pipeline.stages.key_info_extractor",
        "TableRecognitionManager": "pipeline.stages.table_recognition_manager",
    }[name]
    module = import_module(module_name)
    return getattr(module, name)
