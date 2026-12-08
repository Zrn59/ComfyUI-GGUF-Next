# only import if running as a custom node
try:
    import comfy.utils # noqa: F401 - only present when running inside ComfyUI
except ImportError:
    pass
else:
    from .nodes import NODE_CLASS_MAPPINGS as _NODES
    from .nodes_extra import NODE_CLASS_MAPPINGS as _NODES_0_2 # nodes added in 0.2
    NODE_CLASS_MAPPINGS = {**_NODES, **_NODES_0_2}
    NODE_DISPLAY_NAME_MAPPINGS = {k:v.TITLE for k,v in NODE_CLASS_MAPPINGS.items()}
    __all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
