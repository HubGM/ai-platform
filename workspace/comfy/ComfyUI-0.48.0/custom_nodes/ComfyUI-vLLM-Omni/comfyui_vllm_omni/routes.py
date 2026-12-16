# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Same-origin proxy route feeding the ``model`` dropdown.

The browser cannot fetch ``{url}/models`` itself: for remote deployments a
browser-side ``localhost`` resolves to the user's own machine, not to the host
running ComfyUI.
"""

import aiohttp
from aiohttp import web

from .utils.logger import get_logger

logger = get_logger(__name__)

MODELS_ROUTE = "/vllm_omni/models"

# The dropdown is a convenience, not a request path: keep the proxy snappy so
# a dead server degrades to a free-text field instead of freezing the node.
_TIMEOUT = aiohttp.ClientTimeout(total=5.0)


async def fetch_served_models(base_url: str) -> list[str]:
    """GET ``{base_url}/models`` and return the served model ids."""
    # The local service starts on demand. Listing models must not allocate GPUs.
    import h3_local
    h3_local.auth_headers(base_url)
    return [h3_local.MODEL, h3_local.REF_MODEL]


async def models_proxy_response(base_url: str) -> tuple[int, dict]:
    """Validate ``base_url`` and return the ``(status, payload)`` for the proxy route."""
    base_url = base_url.strip()
    if not base_url.startswith(("http://", "https://")):
        return 400, {"error": "an http(s) 'url' query parameter is required"}
    try:
        return 200, {"models": await fetch_served_models(base_url)}
    except Exception as e:  # any upstream failure degrades the dropdown to free text
        logger.warning("model list proxy failed for %s: %s", base_url, e)
        return 502, {"error": str(e)}


def register_routes(prompt_server) -> None:
    """Register the model-list proxy route on the ComfyUI prompt server."""

    @prompt_server.routes.get(MODELS_ROUTE)
    async def vllm_omni_models(request: web.Request) -> web.Response:
        status, payload = await models_proxy_response(request.query.get("url", ""))
        return web.json_response(payload, status=status)
