# coding=utf-8

from typing import Literal, Union
from typing_extensions import Required, TypedDict

from .models._enums import PetKind


class Cat(TypedDict, total=False):
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. CAT.
    :vartype kind: Literal[PetKind.CAT]
    :ivar meow: Required.
    :vartype meow: bool
    """

    name: Required[str]
    """Required."""
    kind: Required[Literal[PetKind.CAT]]
    """Required. CAT."""
    meow: Required[bool]
    """Required."""


class Dog(TypedDict, total=False):
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. DOG.
    :vartype kind: Literal[PetKind.DOG]
    :ivar bark: Required.
    :vartype bark: bool
    """

    name: Required[str]
    """Required."""
    kind: Required[Literal[PetKind.DOG]]
    """Required. DOG."""
    bark: Required[bool]
    """Required."""


PetBase = Union[Cat, Dog]
