"""Essay evaluation agent built with LangGraph."""

"""
/*
these are the main things other files can import from this package
*/
"""
__all__ = ["build_graph", "essay_graph", "run_interactive"]


def __getattr__(name: str):
    """
    /*
    lazy loading — we only import main.py when someone asks for build_graph etc.
    this avoids loading the whole graph when you just import the package name
    */
    """
    if name in __all__:
        from essay_evaluation_agent import main as _main
        return getattr(_main, name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
