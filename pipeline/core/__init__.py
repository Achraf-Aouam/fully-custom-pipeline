"""
Core orchestration modules for the pipeline.

Heavy runtime modules are imported lazily so lightweight utilities such as the
storage layer and test helpers do not require OCR/model dependencies at import
time.
"""

from importlib import import_module


__all__ = ["EnhancedPipeline", "Dispatcher", "WorkerPool", "ResultReceiver", "PipelineManager"]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(name)
    module_name = {
        "EnhancedPipeline": "pipeline.core.enhanced_core",
        "Dispatcher": "pipeline.core.dispatcher",
        "WorkerPool": "pipeline.core.worker_pool",
        "ResultReceiver": "pipeline.core.result_receiver",
        "PipelineManager": "pipeline.core.pipeline_manager",
    }[name]
    module = import_module(module_name)
    return getattr(module, name)
