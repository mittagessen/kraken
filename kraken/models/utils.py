import importlib

from .base import BaseModel


__all__ = ['create_model']


def create_model(name, *args, **kwargs) -> BaseModel:
    """
    Constructs an empty model from the model registry.
    """
    if isinstance(name, type):
        if not issubclass(name, BaseModel):
            raise ValueError(f'`{name}` is not a BaseModel subclass.')
        cls = name
    elif isinstance(name, str):
        try:
            (entry_point,) = importlib.metadata.entry_points(group='kraken.models', name=name)
        except ValueError:
            raise ValueError(f'`{name}` is not in model registry.')
        try:
            cls = entry_point.load()
        except (ImportError, ModuleNotFoundError) as e:
            raise ValueError(f'Failed to load model class {name}: {e}') from e
    else:
        raise ValueError(f'`{name}` is neither type nor string.')

    try:
        return cls(*args, **kwargs)
    except Exception as e:
        raise ValueError(f'Failed to instantiate model {name}: {e}') from e
