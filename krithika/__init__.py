import importlib
from typing import TYPE_CHECKING

from .version import version as __version__

# Then you can be explicit to control what ends up in the namespace,
__all__ = [
    'krithika',
    'ndimageviewer',
    'exoplanetviewer',
    'utils'
]

# Nothing is imported with ``import krithika``: a submodule is only imported when something in it is requested
# (see __getattr__ below). In this way, e.g., ``from krithika import NDImageViewer`` doesn't import juliet.
_classes = {
    'NDImageViewer': 'ndimageviewer',
    'ExoplanetViewer': 'exoplanetviewer',
    'CHEOPSData': 'krithika',
    'julietPlots': 'krithika',
    'ApPhoto': 'krithika',
    'TESSData': 'krithika',
    'KeplerData': 'krithika',
    'SpectroscopicLC': 'krithika',
    'InvertCowanAgolPC': 'krithika',
    'SelectLinDetrend': 'krithika',
}

# This is never executed: it only helps code editors to find the classes and functions
if TYPE_CHECKING:
    from .krithika import *
    from .ndimageviewer import NDImageViewer
    from .exoplanetviewer import ExoplanetViewer
    from .utils import *


def __getattr__(name):
    if name in __all__:
        return importlib.import_module('.' + name, __name__)

    if not name.startswith('_'):
        # Anything that is not in the list of classes above is searched for in utils, and then in krithika.py
        submodules = [_classes[name]] if name in _classes else ['utils', 'krithika']
        for submodule in submodules:
            module = importlib.import_module('.' + submodule, __name__)
            if hasattr(module, name):
                # Saving it, so that this function is called only once per name
                globals()[name] = getattr(module, name)
                return globals()[name]

    raise AttributeError('module ' + repr(__name__) + ' has no attribute ' + repr(name))


def __dir__():
    return sorted( set(globals()) | set(__all__) | set(_classes) )
