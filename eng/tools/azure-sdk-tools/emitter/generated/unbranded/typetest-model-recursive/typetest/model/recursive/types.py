# coding=utf-8

from typing_extensions import Required, TypedDict


class Element(TypedDict, total=False):
    """element.

    :ivar extension:
    :vartype extension: list["Extension"]
    """

    extension: list["Extension"]


class Extension(Element, total=False):
    """extension.

    :ivar extension:
    :vartype extension: list["Extension"]
    :ivar level: Required.
    :vartype level: int
    """

    level: Required[int]
    """Required."""
