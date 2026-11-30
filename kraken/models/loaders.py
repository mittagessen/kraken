"""
kraken.models.loaders
~~~~~~~~~~~~~~~~~~~~~~~~~

Implementation for model metadata and weight loading from various formats.
"""
import json
import logging
import importlib

from os import PathLike
from typing import Union, NewType, Literal, Optional
from pathlib import Path
from collections.abc import Sequence
from packaging.version import Version

from kraken.models.base import BaseModel
from kraken.models.utils import create_model
logger = logging.getLogger(__name__)


_T_tasks = NewType('_T_tasks', Literal['segmentation', 'recognition', 'reading_order'])

__all__ = ['load_models', 'load_coreml', 'load_safetensors']


def load_models(path: Union[str, 'PathLike'], tasks: Optional[Sequence[_T_tasks]] = None) -> list[BaseModel]:
    """
    Tries all loaders in sequence to deserialize models found in file at path.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f'{path} is not a regular file.')
    errors = []
    for loader in importlib.metadata.entry_points(group='kraken.loaders'):
        try:
            return loader.load()(path, tasks=tasks)
        except ValueError as e:
            logger.debug(f'Loader {loader.name} failed for {path}: {e}')
            errors.append((loader.name, e))
            continue
    error_details = '\n'.join(f'  {name}: {err}' for name, err in errors)
    raise ValueError(f'No loader found for {path}. Tried:\n{error_details}')


def load_safetensors(path: Union[str, PathLike], tasks: Optional[Sequence[_T_tasks]] = None) -> list[BaseModel]:
    """
    Loads one or more models in safetensors format and returns them.

    Less models than contained in the model file might be returned depending on
    the selected task filters and installed version of kraken. Model weights
    that are ignored because they do not fit the requested tasks or require a
    newer kraken version will cause a warning to be logged. If no models could
    be loaded an empty list will be returned.

    Args:
        path: Path to the safetensors file.
        tasks: Filter for model types to load from file.

    Returns:
        A list of models.

    Raises:
        ValueError: When model metadata is incomplete or the safetensors file
        is invalid.
        RuntimeError: When there are missing or unexpected keys in the weights
        file.
    """
    from torch import nn
    from safetensors import safe_open, SafetensorError
    from safetensors.torch import load_file
    models = nn.ModuleDict()
    skipped_prefixes = []
    inst_ver = Version(importlib.metadata.version('kraken'))
    try:
        with safe_open(path, framework="pt") as f:
            if (metadata := f.metadata()) is not None:
                try:
                    model_map = json.loads(metadata.get('kraken_meta', 'null'))
                except json.JSONDecodeError as e:
                    raise ValueError(f'Invalid `kraken_meta` JSON in {path}: {e}') from e
                if not isinstance(model_map, dict):
                    raise ValueError(f'Invalid `kraken_meta` metadata in {path}: expected object, got {type(model_map).__name__}.')
                prefixes = list(model_map.keys())
                # construct models
                for prefix in prefixes:
                    model_data = model_map[prefix]
                    if not isinstance(model_data, dict):
                        raise ValueError(f'Invalid metadata for model `{prefix}` in {path}: expected object, got {type(model_data).__name__}.')

                    model_tasks = model_data.get('_tasks', [])
                    if model_tasks is None:
                        model_tasks = []
                    if not isinstance(model_tasks, list) or not all(isinstance(x, str) for x in model_tasks):
                        raise ValueError(f'Invalid `_tasks` for model `{prefix}` in {path}: expected list[str] or null.')
                    if tasks and not set(tasks).intersection(set(model_tasks)):
                        logger.info(f'Model {prefix} in model file {path} not in demanded tasks {tasks}')
                        skipped_prefixes.append(prefix)
                        continue

                    model_name = model_data.get('_model')
                    if not isinstance(model_name, str):
                        raise ValueError(f'Missing or invalid `_model` for model `{prefix}` in {path}.')

                    raw_min_ver = model_data.get('_kraken_min_version')
                    if raw_min_ver is not None:
                        min_ver = Version(raw_min_ver)
                        if min_ver > inst_ver:
                            logger.warning(f'Model {prefix} in model file {path} requires minimum kraken version {min_ver} (installed {inst_ver})')
                            skipped_prefixes.append(prefix)
                            continue

                    model_args = dict(model_data)
                    model_args.pop('_tasks', None)
                    model_args.pop('_kraken_min_version', None)
                    model_args.pop('_model', None)
                    model_args['model_type'] = model_tasks
                    try:
                        model = create_model(model_name, **model_args)
                    except Exception as e:
                        raise ValueError(f'Failed to create model {model_name} (prefix {prefix}) from {path}: {e}') from e

                    min_ver = Version(model._kraken_min_version)
                    if min_ver > inst_ver:
                        logger.warning(f'Model {prefix} in model file {path} requires minimum kraken version {min_ver} (installed {inst_ver})')
                        skipped_prefixes.append(prefix)
                        continue

                    models[prefix] = model
            else:
                raise ValueError(f'No model metadata found in {path}.')
    except SafetensorError as e:
        raise ValueError(f'Invalid safetensors file {path}: {e}') from e
    
    state_dict = load_file(path)
    tied_groups: dict = {}
    for name, t in models.state_dict().items():
        if t.numel() == 0:
            continue
        tied_groups.setdefault((t.device, t.data_ptr(), tuple(t.shape), t.dtype), []).append(name)
    for group in tied_groups.values():
        if len(group) < 2:
            continue
        present = [n for n in group if n in state_dict]
        if not present:
            continue
        src = state_dict[present[0]]
        for name in group:
            state_dict.setdefault(name, src)
    missing, unexpected = models.load_state_dict(state_dict, strict=False)

    # filter out keys belonging to models that were skipped during filtering
    unexpected = [k for k in unexpected if not any(k.startswith(p + '.') for p in skipped_prefixes)]
    if missing or unexpected:
        raise RuntimeError(f'Error(s) in loading state_dict from {path} for {models.__class__.__name__}:\n'
                           f'    Missing key(s): {missing}\n'
                           f'    Unexpected key(s): {unexpected}')
    return list(models.values())


def load_coreml(path: Union[str, PathLike], tasks: Optional[Sequence[_T_tasks]] = None) -> list[BaseModel]:
    """
    Loads a model in CoreML format.

    Args:
        path: Path to the coreml file.
        tasks: Filter for model types to load from file.

    Returns:
        A list of models.

    Raises:
        ValueError: When model metadata is incomplete or the coreml file
        is invalid.
    """
    root_logger = logging.getLogger()
    level = root_logger.getEffectiveLevel()
    root_logger.setLevel(logging.ERROR)
    from coremltools.models import MLModel
    root_logger.setLevel(level)
    from google.protobuf.message import DecodeError

    models = []

    if isinstance(path, PathLike):
        path = path.as_posix()
    try:
        mlmodel = MLModel(path)
    except TypeError as e:
        raise ValueError(f'Failed to load CoreML model {path}: {e}') from e
    except DecodeError as e:
        raise ValueError(f'Failure parsing model protobuf: {e}') from e

    has_kraken_meta = 'kraken_meta' in mlmodel.user_defined_metadata
    try:
        metadata = json.loads(mlmodel.user_defined_metadata.get('kraken_meta', '{}'))
    except json.JSONDecodeError as e:
        raise ValueError(f'Invalid `kraken_meta` JSON in {path}: {e}') from e
    if not isinstance(metadata, dict):
        raise ValueError(f'Invalid `kraken_meta` metadata in {path}: expected object, got {type(metadata).__name__}.')

    # convert kraken < 7 string style model_type to list and validate shape.
    model_type = metadata.get('model_type')
    if isinstance(model_type, str):
        model_type = [model_type] if model_type else []
    if not isinstance(model_type, list) or not model_type or not all(isinstance(x, str) and x for x in model_type):
        if has_kraken_meta:
            raise ValueError(f'Invalid `model_type` metadata in {path}: expected string or list[str], got {type(model_type).__name__}.')
        # Models predating the `kraken_meta` metadata block are always text
        # recognizers as they were created before segmentation models existed.
        logger.warning(f'No `kraken_meta` metadata in {path}; assuming legacy recognition model.')
        model_type = ['recognition']
    metadata['model_type'] = model_type
    vgsl_spec = mlmodel.user_defined_metadata.get('vgsl') or metadata.get('vgsl')
    # avoid passing codec/vgsl twice (once in metadata, once as explicit argument)
    metadata.pop('codec', None)
    metadata.pop('vgsl', None)
    if not vgsl_spec:
        raise ValueError(f'No VGSL spec in model metadata for {path}')

    if tasks and not set(metadata.get('model_type', [])).intersection(set(tasks)):
        logger.info(f'Model file {path} not in demanded tasks {tasks}')
        return []

    try:
        model = create_model('TorchVGSLModel',
                             vgsl=vgsl_spec,
                             codec=json.loads(mlmodel.user_defined_metadata.get('codec', 'null')),
                             **metadata)
    except Exception as e:
        raise ValueError(f'Failed to create TorchVGSLModel from {path}: {e}') from e

    # construct state dict
    weights = {}
    spec = mlmodel.get_spec().neuralNetwork.layers
    from ._coreml import _collect_vgsl_leaves, _coreml_parsers
    leaves = _collect_vgsl_leaves(model.nn)
    for cml_parser in _coreml_parsers:
        weights.update(cml_parser(spec, leaves))

    try:
        model.load_state_dict(weights)
    except Exception as e:
        raise ValueError(f'Failed to load weights from CoreML model {path}: {e}') from e
    models.append(model)

    # construct additional models if auxiliary layers are defined.
    if 'aux_layers' in mlmodel.user_defined_metadata:
        logger.info('Deserializing auxiliary layers.')
        for name in json.loads(mlmodel.user_defined_metadata['aux_layers']).keys():
            if name == 'ro_model':
                level = 'baselines'
            elif name == 'ro_model_regions':
                level = 'regions'
            else:
                logger.warning(f'Unknown auxiliary layer key {name}, skipping.')
                continue
            class_mapping = model.user_metadata.get('class_mapping', {}).get(level, {})
            romlp = create_model('ROMLP', class_mapping=class_mapping, level=level)
            romlp.deserialize(name, mlmodel.get_spec())
            models.append(romlp)

    return models
