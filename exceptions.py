"""
exceptions.py
=============

User-defined exception hierarchy for the DLMDSPWP01 written assignment.

The module defines a small hierarchy of project-specific exceptions that
inherit from a single common base class (:class:`AssignmentError`). Using a
dedicated hierarchy makes it possible to catch *all* project errors with a
single ``except AssignmentError`` clause while still allowing fine-grained
handling of individual failure modes (missing files, malformed data, failed
selection, etc.).

The base class itself inherits from Python's built-in :class:`Exception`,
which satisfies the assignment requirement of combining standard and
user-defined exception handling.
"""


class AssignmentError(Exception):
    """Base class for every project-specific exception.

    All custom exceptions raised anywhere in the program inherit from this
    class, so that callers may catch the whole family at once::

        try:
            ...
        except AssignmentError as err:
            logging.error("Project error: %s", err)
    """


class DataFileError(AssignmentError):
    """Raised when an input CSV file is missing, unreadable or malformed.

    Typical causes are a wrong path, an empty file, or a file whose columns
    do not match the structure expected by the loader.
    """


class ColumnStructureError(DataFileError):
    """Raised when a loaded data frame does not have the expected columns.

    This is a more specific form of :class:`DataFileError`; it is raised, for
    example, when the training data does not contain the columns
    ``x, y1, y2, y3, y4``.
    """


class FunctionSelectionError(AssignmentError):
    """Raised when the least-squares selection of ideal functions fails.

    For instance, this is raised if fewer than four distinct ideal functions
    can be selected for the four training functions.
    """


class MappingError(AssignmentError):
    """Raised when the test-data mapping step cannot be completed.

    This usually indicates an inconsistency between the test x-values and the
    grid of the chosen ideal functions (a missing x-value, for example).
    """
