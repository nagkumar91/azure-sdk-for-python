# coding=utf-8

from enum import Enum
from corehttp.utils import CaseInsensitiveEnumMeta


class PetKind(str, Enum, metaclass=CaseInsensitiveEnumMeta):
    """Type of PetKind."""

    CAT = "cat"
    """CAT."""
    DOG = "dog"
    """DOG."""
