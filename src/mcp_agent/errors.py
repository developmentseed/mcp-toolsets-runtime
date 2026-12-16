"""Errors whose message is written for the user.

A turn that fails ends in ``RUN_ERROR``, and the API usually tells the client
only :data:`~mcp_agent_api.events.RUN_FAILED`: an exception's text can be a
provider's raw response. A :class:`UserFacingError` is the exception to that
rule. Its message goes to the client as it stands, with its ``code``, so raise
one only with a sentence a user can read and act on.
"""


class UserFacingError(Exception):
    """A failure the user is told about in its own words.

    ``code`` is a short, stable name a client can switch on; the message is
    the sentence to show.
    """

    code = "user_facing_error"


class ProviderUnavailable(UserFacingError):
    """The AI model provider was busy or did not respond, every time it was
    asked."""

    code = "provider_unavailable"
