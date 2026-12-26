"""Import heavy (or optional) packages only when they are used for the first time."""
import importlib

import matplotlib


class LazyImport(object):
    """Placeholder for a module, or an object in a module, that is imported when it is first used.

    Parameters
    ----------
    module : str
        Name of the module, e.g., ``'juliet'``.
    name : str or None, optional
        Name of a class or function in the module. If ``None`` (default), it
        is a placeholder for the module itself.

    Examples
    --------
    ``juliet = LazyImport('juliet')`` is equivalent to ``import juliet``, and
    ``Observations = LazyImport('astroquery.mast', 'Observations')`` to
    ``from astroquery.mast import Observations``, but nothing is imported until,
    e.g., ``juliet.load`` or ``Observations.query_object`` is used.
    """

    def __init__(self, module, name=None):
        self._module, self._name, self._object = module, name, None

    def _load(self):
        if self._object is None:
            try:
                # Some packages change matplotlib settings when they are imported (e.g., radvel, which is imported by
                # juliet, changes the font size). This can now happen after users have selected their own settings,
                # so we need to make sure that they are not changed.
                with matplotlib.rc_context():
                    module = importlib.import_module(self._module)
            except ImportError as err:
                raise ImportError(self._module + ' is needed for this functionality of krithika, but it could not be imported: ' + str(err)) from err
            self._object = module if self._name is None else getattr(module, self._name)
        return self._object

    def __getattr__(self, attr):
        # (only called when attr is not found in this class)
        # Special attributes are requested by, e.g., pickle and inspect: they should not import anything
        if attr.startswith('__') and attr.endswith('__') and attr != '__version__':
            raise AttributeError(attr)
        return getattr(self._load(), attr)

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)

    def __repr__(self):
        name = self._module if self._name is None else self._module + '.' + self._name
        return '<LazyImport of ' + name + ( ' (not yet imported)>' if self._object is None else '>' )
