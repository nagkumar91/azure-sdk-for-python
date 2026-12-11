# coding=utf-8

from typing import Literal, Union
from typing_extensions import Required, TypedDict


class Cat(TypedDict, total=False):
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar friend:
    :vartype friend: "PetBase"
    :ivar friends:
    :vartype friends: list["PetBase"]
    :ivar lookup:
    :vartype lookup: dict[str, "PetBase"]
    :ivar kind: Discriminator property for Cat. Required. Default value is "cat".
    :vartype kind: Literal["cat"]
    :ivar meow: Required.
    :vartype meow: bool
    """

    name: Required[str]
    """Required."""
    friend: "PetBase"
    friends: list["PetBase"]
    lookup: dict[str, "PetBase"]
    kind: Required[Literal["cat"]]
    """Discriminator property for Cat. Required. Default value is \"cat\"."""
    meow: Required[bool]
    """Required."""


class Dog(TypedDict, total=False):
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar friend:
    :vartype friend: "PetBase"
    :ivar friends:
    :vartype friends: list["PetBase"]
    :ivar lookup:
    :vartype lookup: dict[str, "PetBase"]
    :ivar kind: Discriminator property for Dog. Required. Default value is "dog".
    :vartype kind: Literal["dog"]
    :ivar bark: Required.
    :vartype bark: bool
    """

    name: Required[str]
    """Required."""
    friend: "PetBase"
    friends: list["PetBase"]
    lookup: dict[str, "PetBase"]
    kind: Required[Literal["dog"]]
    """Discriminator property for Dog. Required. Default value is \"dog\"."""
    bark: Required[bool]
    """Required."""


PetBase = Union[Cat, Dog]
