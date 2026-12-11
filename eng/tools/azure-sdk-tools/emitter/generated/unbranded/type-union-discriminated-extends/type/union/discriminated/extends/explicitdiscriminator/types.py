# coding=utf-8

from typing import Literal, Union
from typing_extensions import Required, TypedDict


class Mammal(TypedDict, total=False):
    """Mammal.

    :ivar kind: Required. Default value is None.
    :vartype kind: Literal[None]
    :ivar name: Required.
    :vartype name: str
    """

    kind: Required[str]
    """Required. Default value is None."""
    name: Required[str]
    """Required."""


class Cat(TypedDict, total=False):
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. Default value is "cat".
    :vartype kind: Literal["cat"]
    :ivar meow: Required.
    :vartype meow: bool
    """

    name: Required[str]
    """Required."""
    kind: Required[Literal["cat"]]
    """Required. Default value is \"cat\"."""
    meow: Required[bool]
    """Required."""


class Dog(TypedDict, total=False):
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. Default value is "dog".
    :vartype kind: Literal["dog"]
    :ivar bark: Required.
    :vartype bark: bool
    """

    name: Required[str]
    """Required."""
    kind: Required[Literal["dog"]]
    """Required. Default value is \"dog\"."""
    bark: Required[bool]
    """Required."""


PetBase = Union[Cat, Dog]
