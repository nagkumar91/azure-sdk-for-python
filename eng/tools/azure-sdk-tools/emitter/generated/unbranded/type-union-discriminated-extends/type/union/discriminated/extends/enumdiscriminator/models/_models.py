# pylint: disable=line-too-long,useless-suppression
# coding=utf-8
# pylint: disable=useless-super-delegation

from typing import Any, Literal, Mapping, overload

from ..._utils.model_base import Model as _Model, rest_discriminator, rest_field
from ._enums import PetKind


class PetBase(_Model):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """PetBase.

    You probably want to use the sub-classes and not this class directly. Known sub-classes are:
    Cat, Dog

    :ivar kind: Required. Known values are: "cat" and "dog".
    :vartype kind: str or ~type.union.discriminated.extends.enumdiscriminator.models.PetKind
    :ivar name: Required.
    :vartype name: str
    """

    __mapping__: dict[str, _Model] = {}
    kind: str = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])
    """Required. Known values are: \"cat\" and \"dog\"."""
    name: str = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        kind: str,
        name: str,
    ) -> None: ...

    @overload
    def __init__(self, mapping: Mapping[str, Any]) -> None:
        """
        :param mapping: raw JSON to initialize the model.
        :type mapping: Mapping[str, Any]
        """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)


class Cat(PetBase, discriminator="cat"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. CAT.
    :vartype kind: str or ~type.union.discriminated.extends.enumdiscriminator.models.PetKind
    :ivar meow: Required.
    :vartype meow: bool
    """

    kind: Literal[PetKind.CAT] = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])  # type: ignore
    """Required. CAT."""
    meow: bool = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        name: str,
        meow: bool,
    ) -> None: ...

    @overload
    def __init__(self, mapping: Mapping[str, Any]) -> None:
        """
        :param mapping: raw JSON to initialize the model.
        :type mapping: Mapping[str, Any]
        """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kind = PetKind.CAT  # type: ignore


class Dog(PetBase, discriminator="dog"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. DOG.
    :vartype kind: str or ~type.union.discriminated.extends.enumdiscriminator.models.PetKind
    :ivar bark: Required.
    :vartype bark: bool
    """

    kind: Literal[PetKind.DOG] = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])  # type: ignore
    """Required. DOG."""
    bark: bool = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        name: str,
        bark: bool,
    ) -> None: ...

    @overload
    def __init__(self, mapping: Mapping[str, Any]) -> None:
        """
        :param mapping: raw JSON to initialize the model.
        :type mapping: Mapping[str, Any]
        """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kind = PetKind.DOG  # type: ignore
