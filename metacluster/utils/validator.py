"""Validation helpers with inclusive list bounds and exclusive tuple bounds."""

from numbers import Integral, Real


def is_in_bound(value, bound):
    if not isinstance(bound, (tuple, list)) or len(bound) != 2:
        raise ValueError("Bounds must be a two-element list or tuple.")
    low, high = bound
    return low < value < high if isinstance(bound, tuple) else low <= value <= high


def is_str_in_list(value: str, my_list: list):
    return isinstance(value, str) and my_list is not None and value in my_list


def _number(name, value, kind, bound):
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ValueError(f"{name} must be {kind.__name__}.")
    if bound is not None and not is_in_bound(value, bound):
        raise ValueError(f"{name} must be in {bound}.")
    return value


def check_int(name: str, value: int, bound=None):
    return int(_number(name, value, Integral, bound))


def check_float(name: str, value: float, bound=None):
    return float(_number(name, value, Real, bound))


def check_str(name: str, value: str, bound=None):
    if not isinstance(value, str) or (bound is not None and not is_str_in_list(value, bound)):
        raise ValueError(f"{name} must be a string from {bound}.")
    return value


def check_bool(name: str, value: bool, bound=(True, False)):
    if not isinstance(value, bool) or value not in bound:
        raise ValueError(f"{name} must be a boolean from {bound}.")
    return value


def _sequence(name, values, bounds, check):
    if not isinstance(values, (tuple, list)) or len(values) < 2:
        raise ValueError(f"{name} must contain at least two numbers.")
    if bounds is not None and len(bounds) != len(values):
        raise ValueError(f"Expected a bound for every item in {name}.")
    for index, value in enumerate(values):
        check(name, value, None if bounds is None else bounds[index])
    return values


def check_tuple_int(name: str, values: tuple, bounds=None):
    return _sequence(name, values, bounds, check_int)


def check_tuple_float(name: str, values: tuple, bounds=None):
    return _sequence(name, values, bounds, check_float)
