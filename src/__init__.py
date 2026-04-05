__all__ = ["PaperPipelineResult", "run_paper_pipeline"]


def __getattr__(name):
    if name in __all__:
        from .pipeline import PaperPipelineResult, run_paper_pipeline

        exports = {
            "PaperPipelineResult": PaperPipelineResult,
            "run_paper_pipeline": run_paper_pipeline,
        }
        return exports[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
