class VisForeException(Exception):
    pass


class UnsupportedFileTypeError(VisForeException):
    pass


class CorruptImageError(VisForeException):
    pass


class AnalysisNotFoundError(VisForeException):
    pass


class ModelUnavailableError(VisForeException):
    pass


class PDFConversionError(VisForeException):
    pass
