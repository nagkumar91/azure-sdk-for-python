# coding=utf-8

from typing import Literal, Union
from typing_extensions import Required, TypedDict


class Cat(TypedDict, total=False):
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar petType: Discriminator property for Cat. Required. Default value is "feline".
    :vartype petType: Literal["feline"]
    :ivar meow: Required.
    :vartype meow: bool
    """

    name: Required[str]
    """Required."""
    petType: Required[Literal["feline"]]
    """Discriminator property for Cat. Required. Default value is \"feline\"."""
    meow: Required[bool]
    """Required."""


class Dog(TypedDict, total=False):
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar petType: Discriminator property for Dog. Required. Default value is "canine".
    :vartype petType: Literal["canine"]
    :ivar bark: Required.
    :vartype bark: bool
    """

    name: Required[str]
    """Required."""
    petType: Required[Literal["canine"]]
    """Discriminator property for Dog. Required. Default value is \"canine\"."""
    bark: Required[bool]
    """Required."""


PetBase = Union[Dog, Cat]
