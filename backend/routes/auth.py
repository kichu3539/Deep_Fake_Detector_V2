from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from sqlalchemy.orm import Session
from backend.config import get_settings
from backend.database import get_db
from backend.models.user import AccountStatus, RevokedToken, User, UserRole, VerificationToken
from backend.schemas.auth import (
    AuthTokenResponse,
    ChangePasswordRequest,
    ForgotPasswordRequest,
    LoginRequest,
    RegisterRequest,
    ResetPasswordRequest,
    UserProfileResponse,
    VerifyEmailRequest,
)
from backend.security.authentication import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.security.authorization import get_current_admin, get_current_user
from backend.security.encryption import generate_secure_token, sha256_hex, write_audit_log

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register_user(payload: RegisterRequest, request: Request, db: Session = Depends(get_db)):
    normalized_email = payload.email.lower().strip()
    if db.query(User).filter(User.email == normalized_email).first():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email is already registered.")

    user = User(
        email=normalized_email,
        full_name=payload.full_name.strip(),
        password_hash=hash_password(payload.password),
        role=UserRole.USER,
        status=AccountStatus.ACTIVE,
        is_verified=False,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    raw_token, token_hash = generate_secure_token()
    db.add(
        VerificationToken(
            user_id=user.id,
            token_hash=token_hash,
            purpose="email_verify",
            expires_at=datetime.now(timezone.utc) + timedelta(hours=24),
        )
    )
    db.commit()

    write_audit_log(
        db,
        action="user.registered",
        actor_user_id=user.id,
        actor_role=user.role.value,
        resource_type="user",
        resource_id=user.id,
        ip_address=_client_ip(request),
    )

    resp = {
        "message": "Registration successful. Verify your email before running analyses.",
        "user": UserProfileResponse.model_validate(user),
    }
    if get_settings().ENVIRONMENT == "development":
        # Exposed only in development to allow local testing without SMTP
        resp["dev_verification_token"] = raw_token
    return resp


@router.post("/verify-email")
def verify_email(payload: VerifyEmailRequest, request: Request, db: Session = Depends(get_db)):
    token_hash = sha256_hex(payload.token.encode("utf-8"))
    record = (
        db.query(VerificationToken)
        .filter(
            VerificationToken.token_hash == token_hash,
            VerificationToken.purpose == "email_verify",
            VerificationToken.used_at.is_(None),
        )
        .first()
    )
    now = datetime.now(timezone.utc)
    if not record or record.expires_at.replace(tzinfo=timezone.utc) < now:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired verification token.")

    user = db.query(User).filter(User.id == record.user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    user.is_verified = True
    record.used_at = now
    db.commit()

    write_audit_log(
        db,
        action="user.email_verified",
        actor_user_id=user.id,
        actor_role=user.role.value,
        resource_type="user",
        resource_id=user.id,
        ip_address=_client_ip(request),
    )
    return {"message": "Email verified successfully."}


@router.post("/login", response_model=AuthTokenResponse)
def user_login(payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email).first()

    if not user or not verify_password(payload.password, user.password_hash):
        write_audit_log(
            db,
            action="user.login_failed",
            ip_address=_client_ip(request),
            details={"email": normalized_email},
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    if user.status != AccountStatus.ACTIVE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=f"Account is {user.status.value}.")

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()

    token, _jti, exp = create_access_token(subject=user.id, role=user.role.value, portal_scope="user")
    response.set_cookie(
        key="vl_user_token",
        value=token,
        httponly=True,
        secure=get_settings().COOKIE_SECURE,
        samesite="lax",
        max_age=get_settings().ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )

    write_audit_log(
        db,
        action="user.login_success",
        actor_user_id=user.id,
        actor_role=user.role.value,
        ip_address=_client_ip(request),
    )
    return AuthTokenResponse(
        access_token=token,
        expires_at=exp,
        user=UserProfileResponse.model_validate(user),
    )


@router.post("/admin/login", response_model=AuthTokenResponse)
def admin_login(payload: LoginRequest, request: Request, response: Response, db: Session = Depends(get_db)):
    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email).first()

    if not user or user.role != UserRole.ADMIN or not verify_password(payload.password, user.password_hash):
        write_audit_log(
            db,
            action="admin.login_failed",
            ip_address=_client_ip(request),
            details={"email": normalized_email},
        )
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid administrator credentials.")

    if user.status != AccountStatus.ACTIVE:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Administrator account is disabled.")

    user.last_login_at = datetime.now(timezone.utc)
    db.commit()

    token, _jti, exp = create_access_token(subject=user.id, role=user.role.value, portal_scope="admin")
    response.set_cookie(
        key="vl_admin_token",
        value=token,
        httponly=True,
        secure=get_settings().COOKIE_SECURE,
        samesite="strict",
        max_age=get_settings().ADMIN_TOKEN_EXPIRE_MINUTES * 60,
    )

    write_audit_log(
        db,
        action="admin.login_success",
        actor_user_id=user.id,
        actor_role=user.role.value,
        ip_address=_client_ip(request),
    )
    return AuthTokenResponse(
        access_token=token,
        expires_at=exp,
        user=UserProfileResponse.model_validate(user),
    )


@router.post("/logout")
def logout(request: Request, response: Response, db: Session = Depends(get_db)):
    auth_header = request.headers.get("Authorization", "")
    raw_tokens = [
        auth_header.replace("Bearer ", "").strip() if auth_header.startswith("Bearer ") else "",
        request.cookies.get("vl_user_token", ""),
        request.cookies.get("vl_admin_token", ""),
    ]

    for tok in set(t for t in raw_tokens if t):
        try:
            claims = decode_access_token(tok)
            if not db.query(RevokedToken).filter(RevokedToken.jti == claims["jti"]).first():
                db.add(
                    RevokedToken(
                        jti=claims["jti"],
                        expires_at=datetime.fromtimestamp(claims["exp"], tz=timezone.utc),
                    )
                )
        except Exception:
            continue
    db.commit()

    response.delete_cookie("vl_user_token")
    response.delete_cookie("vl_admin_token")
    return {"message": "Logged out successfully."}


@router.post("/forgot-password")
def forgot_password(payload: ForgotPasswordRequest, request: Request, db: Session = Depends(get_db)):
    normalized_email = payload.email.lower().strip()
    user = db.query(User).filter(User.email == normalized_email).first()

    resp = {"message": "If an account exists for that email, reset instructions have been issued."}
    if not user:
        return resp

    raw_token, token_hash = generate_secure_token()
    db.add(
        VerificationToken(
            user_id=user.id,
            token_hash=token_hash,
            purpose="password_reset",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=30),
        )
    )
    db.commit()

    write_audit_log(
        db,
        action="user.password_reset_requested",
        actor_user_id=user.id,
        actor_role=user.role.value,
        ip_address=_client_ip(request),
    )
    if get_settings().ENVIRONMENT == "development":
        resp["dev_reset_token"] = raw_token
    return resp


@router.post("/reset-password")
def reset_password(payload: ResetPasswordRequest, request: Request, db: Session = Depends(get_db)):
    token_hash = sha256_hex(payload.token.encode("utf-8"))
    record = (
        db.query(VerificationToken)
        .filter(
            VerificationToken.token_hash == token_hash,
            VerificationToken.purpose == "password_reset",
            VerificationToken.used_at.is_(None),
        )
        .first()
    )
    now = datetime.now(timezone.utc)
    if not record or record.expires_at.replace(tzinfo=timezone.utc) < now:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired reset token.")

    user = db.query(User).filter(User.id == record.user_id).first()
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")

    user.password_hash = hash_password(payload.new_password)
    record.used_at = now
    db.commit()

    write_audit_log(
        db,
        action="user.password_reset_completed",
        actor_user_id=user.id,
        actor_role=user.role.value,
        ip_address=_client_ip(request),
    )
    return {"message": "Password updated successfully."}


@router.get("/me", response_model=UserProfileResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return UserProfileResponse.model_validate(current_user)


@router.get("/admin/me", response_model=UserProfileResponse)
def get_admin_me(current_admin: User = Depends(get_current_admin)):
    return UserProfileResponse.model_validate(current_admin)


@router.post("/change-password")
def change_password(
    payload: ChangePasswordRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not verify_password(payload.current_password, current_user.password_hash):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Current password is incorrect.")

    current_user.password_hash = hash_password(payload.new_password)
    db.commit()

    write_audit_log(
        db,
        action="user.password_changed",
        actor_user_id=current_user.id,
        actor_role=current_user.role.value,
        ip_address=_client_ip(request),
    )
    return {"message": "Password changed successfully."}