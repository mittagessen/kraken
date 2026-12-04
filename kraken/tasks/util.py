"""
kraken.tasks.util
~~~~~~~~~~~~~~~~~

Helpers for resolving model-specific inference configurations.
"""
import difflib
import logging

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn
    from kraken.configs import Config

__all__ = ['config_cls_for', 'resolve_inference_config', 'validate_extra_options']

logger = logging.getLogger(__name__)


def config_cls_for(net: 'nn.Module', default_cls: type['Config']) -> type['Config']:
    """
    Returns the configuration class a model expects in
    `prepare_for_inference()`.

    Args:
        net: Model to return the configuration class for.
        default_cls: Configuration class to use for models that do not declare
                     `inference_config_cls`.

    Returns:
        The class declared in the model's `inference_config_cls`, or
        `default_cls` if the model declares none.

    Raises:
        ValueError: When the model declares a class that is not a subclass of
        `default_cls`.
    """
    cfg_cls = getattr(net, 'inference_config_cls', None)
    if cfg_cls is None:
        return default_cls
    if not (isinstance(cfg_cls, type) and issubclass(cfg_cls, default_cls)):
        raise ValueError(f'`inference_config_cls` of model {type(net).__name__} is '
                         f'{getattr(cfg_cls, "__name__", cfg_cls)} which does not subclass '
                         f'{default_cls.__name__}.')
    return cfg_cls


def resolve_inference_config(net: 'nn.Module',
                             config: 'Config',
                             default_cls: type['Config']) -> 'Config':
    """
    Rebuilds a configuration into the configuration class declared by a model,
    applying the values in the configuration's `extra_options` on top.

    Only the options the model's configuration class actually accepts are
    applied; options meant for other models in the same collection are left
    out instead of relying on them being silently discarded.

    Args:
        net: Model to resolve the configuration for.
        config: Configuration to rebuild.
        default_cls: Configuration class to use for models that do not declare
                     `inference_config_cls`.

    Returns:
        An instance of the model's configuration class. If `config` already is
        an instance of that class and no extra options are set, `config` is
        returned unchanged.

    Raises:
        ValueError: When the model declares a configuration class that is not
        a subclass of `default_cls`.
    """
    cfg_cls = config_cls_for(net, default_cls)
    if isinstance(config, cfg_cls):
        if not config.extra_options:
            return config
        # the configuration handed in is more specific than the class the
        # model declares. Rebuilding into `cfg_cls` would drop its fields.
        cfg_cls = type(config)
    fields = set(vars(cfg_cls())) - {'extra_options'}
    options = {k: v for k, v in config.extra_options.items() if k in fields}
    return cfg_cls(**{**config.to_kwargs(), **options})


def validate_extra_options(nets: list['nn.Module'],
                           config_or_options,
                           default_cls: type['Config']) -> None:
    """
    Checks that every key in a set of extra options is accepted by the
    configuration class of at least one model.

    Args:
        nets: Models whose configuration classes make up the accepted option
              set.
        config_or_options: A configuration object (its `extra_options` are
                           validated) or a plain option dict.
        default_cls: Configuration class assumed for models that do not
                     declare `inference_config_cls`.

    Raises:
        ValueError: When an option is not a field of any model's configuration
        class, or when a model declares a configuration class that is not a
        subclass of `default_cls`.
    """
    extra_options = getattr(config_or_options, 'extra_options', config_or_options) or {}
    if not extra_options:
        return
    fields_by_net = {}
    for net in nets:
        cfg_cls = config_cls_for(net, default_cls)
        fields_by_net[net] = set(vars(cfg_cls())) - {'extra_options'}
    union = set().union(*fields_by_net.values()) if fields_by_net else set()
    for key in extra_options:
        if key not in union:
            msg = f'Unknown option `{key}` for model(s) {", ".join(type(net).__name__ for net in nets)}.'
            if (matches := difflib.get_close_matches(key, union, n=1)):
                msg += f' Did you mean `{matches[0]}`?'
            raise ValueError(msg)
        recipients = [type(net).__name__ for net, fields in fields_by_net.items() if key in fields]
        logger.info(f'Extra option `{key}` applies to {", ".join(recipients)}.')
