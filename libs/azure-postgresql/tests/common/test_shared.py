import base64
import hashlib
import hmac
import json
from contextlib import nullcontext

import pytest
from azure.core.credentials import AccessToken, TokenCredential

from langchain_azure_postgresql.common import BasicAuth
from langchain_azure_postgresql.common._shared import (
    TOKEN_CREDENTIAL_SCOPE,
    get_username_password,
)


class TestGetUsernamePassword:
    def test_it_works(self, credentials: BasicAuth | TokenCredential) -> None:
        if isinstance(credentials, BasicAuth):
            username, password = get_username_password(credentials)
            assert username == credentials.username, (
                "Username should match BasicAuth username"
            )
            assert password == credentials.password, (
                "Password should match BasicAuth password"
            )
        elif isinstance(credentials, TokenCredential):
            token = credentials.get_token(TOKEN_CREDENTIAL_SCOPE)
            username, password = get_username_password(token)
            assert len(username) > 0, "Username should not be empty for TokenCredential"
            assert password == token.token, (
                "Password should match TokenCredential token"
            )

    def test_invalid_credentials_type(self) -> None:
        with pytest.raises(TypeError, match="Invalid credentials type"):
            get_username_password("invalid_credentials_type")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ["payload", "username"],
        [
            ({"upn": "test_user_1"}, nullcontext("test_user_1")),
            ({"unique_name": "test_user_2"}, nullcontext("test_user_2")),
            (
                {"upn": "test_user_3", "unique_name": "test_user_4"},
                nullcontext("test_user_3"),
            ),
            (
                {"no-upn-or-unique_name": "test_user_5"},
                pytest.raises(
                    ValueError, match="User name not found in JWT token header"
                ),
            ),
        ],
        ids=[
            "only-upn",
            "only-unique_name",
            "upn-over-unique_name",
            "no-upn-or-unique_name",
        ],
    )
    def test_mock_it_works(
        self, payload: dict, username: nullcontext | pytest.RaisesExc
    ) -> None:
        _header = {"alg": "HS256", "typ": "JWT"}
        _header_encoded = base64.urlsafe_b64encode(
            json.dumps(_header).encode()
        ).decode()
        _payload_encoded = base64.urlsafe_b64encode(
            json.dumps(payload).encode()
        ).decode()
        h = hmac.new(
            b"secret",
            ".".join([_header_encoded, _payload_encoded]).encode(),
            hashlib.sha256,
        )
        _signature = base64.urlsafe_b64encode(h.digest()).decode()
        token = AccessToken(
            ".".join([_header_encoded, _payload_encoded, _signature]), -1
        )
        with username as expected_username:
            username_, password = get_username_password(token)
            assert username_ == expected_username, (
                "Username should match expected username from JWT token"
            )
            assert password == token.token, (
                "Password should match TokenCredential token"
            )

    def test_base64url_payload(self) -> None:
        """A payload with "-" or "_" (base64url) decodes to the right user."""

        # Real JWTs are base64url encoded without padding (RFC 7515). Here the
        # "?" in the name puts a "_" in the encoded payload.
        def encode(data: dict) -> str:
            raw = json.dumps(data).encode()
            return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

        payload = {"upn": "ali@contoso.com", "name": "ab?c"}
        _payload_encoded = encode(payload)
        assert "-" in _payload_encoded or "_" in _payload_encoded
        token = AccessToken(
            ".".join([encode({"alg": "RS256", "typ": "JWT"}), _payload_encoded, "sig"]),
            -1,
        )
        username, password = get_username_password(token)
        assert username == "ali@contoso.com"
        assert password == token.token
