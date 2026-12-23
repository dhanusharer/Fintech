"""
src/core/auth.py
JWT Authentication, Argon2 password hashing, and Role-Based Access Control (RBAC)
for MULE-X Phase 3 (INVESTIGATOR, SUPERVISOR, ADMIN).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
import jwt
from pwdlib import PasswordHash
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.core.audit import record_audit_event
from src.core.config import settings
from src.db.models import UserRecord
from src.db.session import get_db

password_hasher = PasswordHash.recommended()
bearer_scheme = HTTPBearer(auto_error=False)


class UserRole(str, Enum):
    INVESTIGATOR = "INVESTIGATOR"
    SUPERVISOR = "SUPERVISOR"
    ADMIN = "ADMIN"


class AuthenticatedUser(BaseModel):
    user_id: str
    username: str
    full_name: str
    role: UserRole
    department: str


DEV_SEED_USERS = [
    ("USR-INV-01", "investigator1", "Aarav Nair (L1 Investigator)", "mulex-dev-inv-2026!", UserRole.INVESTIGATOR, "FIU Triage"),
    ("USR-SUP-01", "supervisor1", "Meera Iyer (AML Supervisor)", "mulex-dev-sup-2026!", UserRole.SUPERVISOR, "FIU Escalations"),
    ("USR-ADM-01", "admin1", "System Administrator", "mulex-dev-adm-2026!", UserRole.ADMIN, "Platform Security"),
]


def hash_password(plain_password: str) -> str:
    return password_hasher.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return password_hasher.verify(plain_password, hashed_password)


def create_access_token(user: UserRecord, expires_minutes: Optional[int] = None) -> str:
    exp_mins = int(expires_minutes or settings.jwt_expire_minutes)
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user.user_id,
        "username": user.username,
        "full_name": user.full_name,
        "role": user.role,
        "department": user.department,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=exp_mins)).timestamp()),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def decode_access_token(token: str) -> AuthenticatedUser:
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "username", "role", "exp"]},
        )
        return AuthenticatedUser(
            user_id=str(payload["sub"]),
            username=str(payload["username"]),
            full_name=str(payload.get("full_name", payload["username"])),
            role=UserRole(str(payload["role"])),
            department=str(payload.get("department", "Financial Crime Operations")),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def seed_default_dev_users(db: Session) -> None:
    """Populate deterministic local dev accounts only in non-production environments when users table is empty."""
    if settings.environment == "production" or not settings.bootstrap_dev_users:
        return
    if db.query(UserRecord).count() > 0:
        return
    for uid, uname, fname, pw, role, dept in DEV_SEED_USERS:
        db.add(
            UserRecord(
                user_id=uid,
                username=uname,
                full_name=fname,
                password_hash=hash_password(pw),
                role=role.value,
                department=dept,
                is_active=True,
            )
        )
    db.commit()


def get_current_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthenticatedUser:
    if creds is None or not creds.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication credentials were not provided",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth_user = decode_access_token(creds.credentials)
    db_user = db.query(UserRecord).filter(UserRecord.user_id == auth_user.user_id).first()
    if db_user is None or not db_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authenticated user account is inactive or missing",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.user = auth_user
    return auth_user


def get_optional_read_user(
    request: Request,
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[AuthenticatedUser]:
    """
    Dependency for analytical GET endpoints:
    - Enforces JWT strictly when `settings.should_enforce_read_auth()` is True (production default).
    - Allows anonymous local development / legacy Phase 1 regression tests when False, while still validating bearer tokens if supplied.
    """
    if settings.should_enforce_read_auth():
        return get_current_user(request=request, creds=creds, db=db)
    if creds and creds.credentials:
        return get_current_user(request=request, creds=creds, db=db)
    return None


def require_roles(*allowed_roles: UserRole):
    def _role_guard(
        request: Request,
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> AuthenticatedUser:
        if user.role not in allowed_roles:
            record_audit_event(
                db,
                actor_id=user.user_id,
                actor_role=user.role.value,
                action="AUTHZ_DENIED",
                resource_type="endpoint",
                resource_id=str(request.url.path),
                auth_context={"required_roles": [r.value for r in allowed_roles], "actual_role": user.role.value},
            )
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{user.role.value}' lacks permission; requires one of {[r.value for r in allowed_roles]}",
            )
        return user

    return _role_guard
