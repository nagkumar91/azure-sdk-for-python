# pylint: disable=line-too-long,useless-suppression
# coding=utf-8
# pylint: disable=useless-super-delegation

from typing import Any, Literal, Mapping, overload

from ..._utils.model_base import Model as _Model, rest_discriminator, rest_field


class PetBase(_Model):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """PetBase.

    You probably want to use the sub-classes and not this class directly. Known sub-classes are:
    Cat, Dog

    :ivar kind: Required. Default value is None.
    :vartype kind: str
    :ivar name: Required.
    :vartype name: str
    """

    __mapping__: dict[str, _Model] = {}
    kind: str = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])
    """Required. Default value is None."""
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


class Mammal(PetBase):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Mammal.

    :ivar kind: Required. Default value is None.
    :vartype kind: str
    :ivar name: Required.
    :vartype name: str
    """

    __mapping__: dict[str, _Model] = {}
    kind: str = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])
    """Required. Default value is None."""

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


class Cat(Mammal, discriminator="cat"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. Default value is "cat".
    :vartype kind: str
    :ivar meow: Required.
    :vartype meow: bool
    """

    kind: Literal["cat"] = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])  # type: ignore
    """Required. Default value is \"cat\"."""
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
        self.kind = "cat"  # type: ignore


getattr(Mammal.__bases__[0], "__mapping__")["cat"] = Cat


class Dog(PetBase, discriminator="dog"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar kind: Required. Default value is "dog".
    :vartype kind: str
    :ivar bark: Required.
    :vartype bark: bool
    """

    kind: Literal["dog"] = rest_discriminator(name="kind", visibility=["read", "create", "update", "delete", "query"])  # type: ignore
    """Required. Default value is \"dog\"."""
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
        self.kind = "dog"  # type: ignore
