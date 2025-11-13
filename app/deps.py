import os
from fastapi import Depends, HTTPException, Header
from jose import jwt
import httpx

JWT_ISSUER = os.getenv("JWT_ISSUER")
JWKS_URL = os.getenv("JWKS_URL")

_jwks_cache = None

async def get_jwks():
    global _jwks_cache
    if _jwks_cache:
        return _jwks_cache
    async with httpx.AsyncClient(timeout=10) as client:
        r = await client.get(JWKS_URL)
        r.raise_for_status()
        _jwks_cache = r.json()
        return _jwks_cache

async def get_current_user(authorization: str | None = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing Bearer token")
    token = authorization.split()[1]
    jwks = await get_jwks()
    try:
        header = jwt.get_unverified_header(token)
        key = next(k for k in jwks["keys"] if k["kid"] == header["kid"])
        payload = jwt.decode(
            token,
            key,
            algorithms=[key["alg"]],
            options={"verify_aud": False},
            issuer=JWT_ISSUER,
        )
    except Exception:
        raise HTTPException(401, "Invalid token")
    return {"id": payload.get("sub"), "email": payload.get("email")}
