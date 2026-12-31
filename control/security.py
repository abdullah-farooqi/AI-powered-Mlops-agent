"""Keycloak access token validation and role checks."""

import os

import jwt
from fastapi import Depends, HTTPException, Request


def current_user(request: Request) -> dict:
    header = request.headers.get("authorization", "")
    if not header.startswith("Bearer "):
        raise HTTPException(401, "Bearer token required")
    issuer = os.getenv("OIDC_ISSUER")
    audience = os.getenv("OIDC_AUDIENCE")
    jwks_url = os.getenv("OIDC_JWKS_URL")
    if not all((issuer, audience, jwks_url)):
        raise HTTPException(503, "OIDC is not configured")
    token = header[7:]
    try:
        key = jwt.PyJWKClient(jwks_url).get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["RS256"], audience=audience, issuer=issuer)
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid access token") from None
    except Exception:
        raise HTTPException(503, "Identity service unavailable") from None
    if not claims.get("sub"):
        raise HTTPException(401, "Token has no subject")
    return {"id": claims["sub"], "name": claims.get("preferred_username", claims["sub"]),
            "roles": set(claims.get("realm_access", {}).get("roles", []))}


def require_role(role: str):
    def check(user: dict = Depends(current_user)) -> dict:
        if role == "viewer" and user["roles"].intersection({"viewer", "operator", "admin"}):
            return user
        if role == "operator" and user["roles"].intersection({"operator", "admin"}):
            return user
        if role == "admin" and "admin" in user["roles"]:
            return user
        raise HTTPException(403, "Role does not permit this action")
    return check
