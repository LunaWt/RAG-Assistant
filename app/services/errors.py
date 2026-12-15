class DocumentError(ValueError):
    """An application-authored refusal safe to publish in an indexing job.

    A dependency's ValueError is not public by default. Keep the underlying
    exception as the cause, never as part of this message.
    """
