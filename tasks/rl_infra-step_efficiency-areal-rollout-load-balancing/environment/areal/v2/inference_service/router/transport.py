# SPDX-License-Identifier: Apache-2.0
"""Transport used for one generation on a leased SGLang backend."""

from contextlib import asynccontextmanager


@asynccontextmanager
async def generation_response(session, method, url, **kwargs):
    async with session.request(method, url, **kwargs) as response:
        yield response
