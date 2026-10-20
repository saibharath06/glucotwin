"""Domain exception hierarchy."""

from __future__ import annotations


class GlucoTwinError(Exception):
    """Base class for all GlucoTwin domain errors."""


class DataValidationError(GlucoTwinError, ValueError):
    """A single value failed validation."""


class FutureTimestampError(DataValidationError):
    """A timestamp lies beyond the allowed future tolerance."""


class IngestionSchemaError(GlucoTwinError):
    """A whole file, or its column layout, is not acceptable."""


class DuplicateRecordError(GlucoTwinError):
    """An insert would create a record that already exists."""


class UnknownPatientError(GlucoTwinError):
    """A referenced patient does not exist."""


class SchemaVersionError(GlucoTwinError):
    """The database schema version is incompatible with this code."""
