# coding=utf-8
# pylint: disable=useless-super-delegation

from typing import Any, Literal, Mapping, overload

from ..._utils.model_base import Model as _Model, rest_discriminator, rest_field


class PetBase(_Model):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """PetBase.

    You probably want to use the sub-classes and not this class directly. Known sub-classes are:
    Dog, Cat

    :ivar pet_type: Discriminator property for PetBase. Required. Default value is None.
    :vartype pet_type: str
    :ivar name: Required.
    :vartype name: str
    """

    __mapping__: dict[str, _Model] = {}
    pet_type: str = rest_discriminator(name="petType")
    """Discriminator property for PetBase. Required. Default value is None."""
    name: str = rest_field(visibility=["read", "create", "update", "delete", "query"])
    """Required."""

    @overload
    def __init__(
        self,
        *,
        pet_type: str,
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


class Cat(PetBase, discriminator="feline"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Cat.

    :ivar name: Required.
    :vartype name: str
    :ivar pet_type: Discriminator property for Cat. Required. Default value is "feline".
    :vartype pet_type: str
    :ivar meow: Required.
    :vartype meow: bool
    """

    pet_type: Literal["feline"] = rest_discriminator(name="petType")  # type: ignore
    """Discriminator property for Cat. Required. Default value is \"feline\"."""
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
        self.pet_type = "feline"  # type: ignore


class Dog(PetBase, discriminator="canine"):  # pylint: disable=docstring-keyword-should-match-keyword-only
    """Dog.

    :ivar name: Required.
    :vartype name: str
    :ivar pet_type: Discriminator property for Dog. Required. Default value is "canine".
    :vartype pet_type: str
    :ivar bark: Required.
    :vartype bark: bool
    """

    pet_type: Literal["canine"] = rest_discriminator(name="petType")  # type: ignore
    """Discriminator property for Dog. Required. Default value is \"canine\"."""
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
        self.pet_type = "canine"  # type: ignore
