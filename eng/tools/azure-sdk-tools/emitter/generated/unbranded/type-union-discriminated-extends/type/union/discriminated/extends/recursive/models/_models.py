# coding=utf-8
# pylint: disable=useless-super-delegation

from typing import Any, Literal, Mapping, Optional, TYPE_CHECKING, overload

from ..._utils.model_base import Model as _Model, rest_discriminator, rest_field

if TYPE_CHECKING:
    from .. import models as _models


class PetBase(_Model):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """PetBase.

    You probably want to use the sub-classes and not this class directly. Known sub-classes are:
    Cat, Dog

    :ivar kind: Discriminator property for PetBase. Required. Default value is None.
    :vartype kind: str
    :ivar name: Required.
    :vartype name: str
    :ivar friend:
    :vartype friend: ~type.union.discriminated.extends.recursive.models.PetBase
    :ivar friends:
    :vartype friends: list[~type.union.discriminated.extends.recursive.models.PetBase]
    :ivar lookup:
    :vartype lookup: dict[str, ~type.union.discriminated.extends.recursive.models.PetBase]
    """

    __mapping__: dict[str, _Model] = {}
    kind: str = rest_discriminator(name="kind")
    """Discriminator property for PetBase. Required. Default value is None."""
    name: str = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""
    friend: Optional["_models.PetBase"] = rest_field(visibility=["read", "create", "update", "delete", "query"])
    friends: Optional[list["_models.PetBase"]] = rest_field(visibility=["read", "create", "update", "delete", "query"])
    lookup: Optional[dict[str, "_models.PetBase"]] = rest_field(
        visibility=["read", "create", "update", "delete", "query"]
    )

    @overload
    def __init__(
        self,
        *,
        kind: str,
        name: str,
        friend: Optional["_models.PetBase"] = None,
        friends: Optional[list["_models.PetBase"]] = None,
        lookup: Optional[dict[str, "_models.PetBase"]] = None,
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
    :ivar friend:
    :vartype friend: ~type.union.discriminated.extends.recursive.models.PetBase
    :ivar friends:
    :vartype friends: list[~type.union.discriminated.extends.recursive.models.PetBase]
    :ivar lookup:
    :vartype lookup: dict[str, ~type.union.discriminated.extends.recursive.models.PetBase]
    :ivar kind: Discriminator property for Cat. Required. Default value is "cat".
    :vartype kind: str
    :ivar meow: Required.
    :vartype meow: bool
    """

    kind: Literal["cat"] = rest_discriminator(name="kind")  # type: ignore
    """Discriminator property for Cat. Required. Default value is \"cat\"."""
    meow: bool = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        name: str,
        meow: bool,
        friend: Optional["_models.PetBase"] = None,
        friends: Optional[list["_models.PetBase"]] = None,
        lookup: Optional[dict[str, "_models.PetBase"]] = None,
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


class Dog(PetBase, discriminator="dog"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar friend:
    :vartype friend: ~type.union.discriminated.extends.recursive.models.PetBase
    :ivar friends:
    :vartype friends: list[~type.union.discriminated.extends.recursive.models.PetBase]
    :ivar lookup:
    :vartype lookup: dict[str, ~type.union.discriminated.extends.recursive.models.PetBase]
    :ivar kind: Discriminator property for Dog. Required. Default value is "dog".
    :vartype kind: str
    :ivar bark: Required.
    :vartype bark: bool
    """

    kind: Literal["dog"] = rest_discriminator(name="kind")  # type: ignore
    """Discriminator property for Dog. Required. Default value is \"dog\"."""
    bark: bool = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        name: str,
        bark: bool,
        friend: Optional["_models.PetBase"] = None,
        friends: Optional[list["_models.PetBase"]] = None,
        lookup: Optional[dict[str, "_models.PetBase"]] = None,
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
