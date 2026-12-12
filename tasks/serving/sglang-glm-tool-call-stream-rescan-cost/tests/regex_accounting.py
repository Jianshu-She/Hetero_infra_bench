"""Deterministic count of the text handed to Python's regular-expression engine.

`install()` must run before any `sglang` module is imported. After that:

* every pattern object that code inside the `sglang` package obtains from
  `re.compile(...)` is a thin wrapper that behaves like the real pattern and
  adds up, for each call, how many characters of the subject string the call
  may look at (from its start position to its end position);
* the module-level functions (`re.search`, `re.match`, `re.findall`, ...) do
  the same, with the whole subject string.

Nothing is counted unless a `Window` is open, and nothing here depends on the
name of any attribute, function or class of the code under test. The number is
an exact integer: it is the same on every machine and on every run.
"""

import re
import sys

_PREFIX = "sglang"
_MAX = sys.maxsize

_state = {"active": False, "chars": 0, "calls": 0}
_orig = {}


def _add(string, pos=0, endpos=_MAX):
    if not _state["active"]:
        return
    try:
        n = len(string)
    except TypeError:
        return
    if pos < 0:
        pos = 0
    if endpos > n:
        endpos = n
    _state["calls"] += 1
    if endpos > pos:
        _state["chars"] += endpos - pos


class CountingPattern:
    """Stands in for a compiled pattern; delegates everything to the real one."""

    __slots__ = ("_real",)

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    # calls that take (string, pos, endpos)
    def search(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.search(string, pos, endpos)

    def match(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.match(string, pos, endpos)

    def fullmatch(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.fullmatch(string, pos, endpos)

    def findall(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.findall(string, pos, endpos)

    def finditer(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.finditer(string, pos, endpos)

    def scanner(self, string, pos=0, endpos=_MAX):
        _add(string, pos, endpos)
        return self._real.scanner(string, pos, endpos)

    # calls that take the whole string
    def split(self, string, maxsplit=0):
        _add(string)
        return self._real.split(string, maxsplit)

    def sub(self, repl, string, count=0):
        _add(string)
        return self._real.sub(repl, string, count)

    def subn(self, repl, string, count=0):
        _add(string)
        return self._real.subn(repl, string, count)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __repr__(self):
        return repr(self._real)

    def __eq__(self, other):
        return self._real == _unwrap(other)

    def __hash__(self):
        return hash(self._real)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def _unwrap(pattern):
    return pattern._real if isinstance(pattern, CountingPattern) else pattern


def _caller_is_under_test(depth=2):
    name = sys._getframe(depth).f_globals.get("__name__", "")
    return name == _PREFIX or name.startswith(_PREFIX + ".")


def _compile(pattern, flags=0):
    real = _orig["compile"](_unwrap(pattern), flags)
    if _caller_is_under_test():
        return CountingPattern(real)
    return real


def _wrap_string_second(name):
    orig = _orig[name]

    def wrapper(pattern, string, *args, **kwargs):
        _add(string)
        return orig(_unwrap(pattern), string, *args, **kwargs)

    wrapper.__name__ = name
    return wrapper


def _wrap_string_third(name):
    orig = _orig[name]

    def wrapper(pattern, repl, string, *args, **kwargs):
        _add(string)
        return orig(_unwrap(pattern), repl, string, *args, **kwargs)

    wrapper.__name__ = name
    return wrapper


def install():
    if _orig:
        return
    loaded = [m for m in sys.modules if m == _PREFIX or m.startswith(_PREFIX + ".")]
    if loaded:
        raise RuntimeError(
            "regex accounting must be installed before sglang is imported; "
            f"already loaded: {loaded[:3]}"
        )
    for name in (
        "compile",
        "search",
        "match",
        "fullmatch",
        "findall",
        "finditer",
        "split",
        "sub",
        "subn",
    ):
        _orig[name] = getattr(re, name)
    re.compile = _compile
    for name in ("search", "match", "fullmatch", "findall", "finditer", "split"):
        setattr(re, name, _wrap_string_second(name))
    for name in ("sub", "subn"):
        setattr(re, name, _wrap_string_third(name))


class Window:
    """Context manager: counts regular-expression input while it is open."""

    def __enter__(self):
        if not _orig:
            raise RuntimeError("regex accounting is not installed")
        _state.update(active=True, chars=0, calls=0)
        return self

    def __exit__(self, *exc):
        _state["active"] = False
        self.chars = _state["chars"]
        self.calls = _state["calls"]
        return False
