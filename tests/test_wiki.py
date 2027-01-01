from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from vandalbot.errors import WikiError
from vandalbot.wiki import MediaWikiClient


class WikiEditTests(unittest.TestCase):
    def test_edit_failure_and_captcha_raise(self) -> None:
        client = MediaWikiClient.__new__(MediaWikiClient)
        client.allow_writes = True
        client.auth = SimpleNamespace(mode="botpassword")
        client._csrf = "token"
        client._request = Mock(
            return_value={"edit": {"result": "Failure", "captcha": {"type": "hcaptcha"}}}
        )
        with self.assertRaises(WikiError) as ctx:
            client.edit(title="Page", text="text", summary="summary")
        self.assertEqual(ctx.exception.code, "captcha")


if __name__ == "__main__":
    unittest.main()
