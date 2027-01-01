"""Named collections that additions join without edits to the core."""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING

from .errors import RegistryError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


class Registry[T]:
    """A named collection of one kind of part, such as sources or views.

    Parameters
    ----------
    kind
        What the registry holds, in the singular. Used in error messages.
    """

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._items: dict[str, T] = {}

    def add(self, name: str, item: T) -> None:
        """Store an item, refusing a name that is already taken."""
        if name in self._items:
            msg = f"The {self.kind} {name!r} is already registered"
            raise RegistryError(msg)
        self._items[name] = item

    def register[U](self, name: str) -> Callable[[U], U]:
        """Return a decorator that stores a class or function under a name."""

        def decorate(item: U) -> U:
            self.add(name, item)  # type: ignore[arg-type]
            return item

        return decorate

    def remove(self, name: str) -> None:
        """Take an item out, mainly so that tests can clean up."""
        self.get(name)
        del self._items[name]

    def get(self, name: str) -> T:
        """Return the item with this name, or suggest a close match."""
        try:
            return self._items[name]
        except KeyError:
            close = difflib.get_close_matches(name, self._items, n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            msg = f"There is no {self.kind} called {name!r}{hint}"
            raise RegistryError(msg) from None

    def __contains__(self, name: object) -> bool:
        """Say whether a name is registered."""
        return name in self._items

    def __iter__(self) -> Iterator[str]:
        """Iterate over the registered names in alphabetical order."""
        return iter(sorted(self._items))

    def __len__(self) -> int:
        """Count the registered items."""
        return len(self._items)
