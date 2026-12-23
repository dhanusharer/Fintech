"""
src/api/v1/auth.py
Authentication and RBAC user management endpoints (/api/v1/auth/*).
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional
import uuid
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.core.audit import record_audit_event
from src.core.auth import (
    AuthenticatedUser,
    UserRole,
    create_access_token,
    get_current_user,
    hash_password,
    require_roles,
    verify_password,
)
from src.db.models import UserRecord
from src.db.session import get_db

router = APIRouter(prefix="/auth", tags=["Authentication & RBAC"])


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthenticatedUser


class UserCreateRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    full_name: str = Field(..., min_length=2, max_length=128)
    password: str = Field(..., min_length=8, max_length=128)
    role: UserRole = UserRole.INVESTIGATOR
    department: str = Field(default="Financial Crime Operations", max_length=64)


class UserSummary(BaseModel):
    user_id: str
    username: str
    full_name: str
    role: UserRole
    department: str
    is_active: bool
    created_at: datetime


@router.post("/login", response_model=TokenResponse, summary="Authenticate Investigator / Supervisor / Admin")
def login(request: Request, payload: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(UserRecord).filter(UserRecord.username == payload.username).first()
    if user is None or not user.is_active or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(user)
    auth_user = AuthenticatedUser(
        user_id=user.user_id,
        username=user.username,
        full_name=user.full_name,
        role=UserRole(user.role),
        department=user.department,
    )
    record_audit_event(
        db,
        actor_id=user.user_id,
        actor_role=user.role,
        action="USER_LOGIN",
        resource_type="auth_session",
        resource_id=user.user_id,
        auth_context={"client_ip": request.client.host if request.client else None},
    )
    db.commit()
    return TokenResponse(access_token=token, user=auth_user)


@router.get("/me", response_model=AuthenticatedUser, summary="Get Current Authenticated User")
def get_me(user: AuthenticatedUser = Depends(get_current_user)):
    return user


@router.get("/users", response_model=List[UserSummary], summary="List Users (Supervisor / Admin)")
def list_users(
    _user: AuthenticatedUser = Depends(require_roles(UserRole.SUPERVISOR, UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    rows = db.query(UserRecord).order_by(UserRecord.created_at.asc()).all()
    return [
        UserSummary(
            user_id=r.user_id,
            username=r.username,
            full_name=r.full_name,
            role=UserRole(r.role),
            department=r.department,
            is_active=bool(r.is_active),
            created_at=r.created_at,
        )
        for r in rows
    ]


@router.post("/users", response_model=UserSummary, status_code=201, summary="Create User (Admin Only)")
def create_user(
    payload: UserCreateRequest,
    actor: AuthenticatedUser = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
):
    existing = db.query(UserRecord).filter(UserRecord.username == payload.username).first()
    if existing is not None:
        raise HTTPException(status_code=409, detail=f"Username '{payload.username}' already exists")
    row = UserRecord(
        user_id=f"USR-{uuid.uuid4().hex[:8].upper()}",
        username=payload.username,
        full_name=payload.full_name,
        password_hash=hash_password(payload.password),
        role=payload.role.value,
        department=payload.department,
        is_active=True,
    )
    db.add(row)
    record_audit_event(
        db,
        actor_id=actor.user_id,
        actor_role=actor.role.value,
        action="USER_CREATED",
        resource_type="user",
        resource_id=row.user_id,
        new_state={"username": row.username, "role": row.role, "department": row.department},
    )
    db.commit()
    db.refresh(row)
    return UserSummary(
        user_id=row.user_id,
        username=row.username,
        full_name=row.full_name,
        role=UserRole(row.role),
        department=row.department,
        is_active=bool(row.is_active),
        created_at=row.created_at,
    )
