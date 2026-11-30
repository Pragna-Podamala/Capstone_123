
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.audit import audit
from app.core.config import Settings
from app.core.database import utcnow
from app.core.deps import get_current_user, get_db, get_settings_dep
from app.core.security import create_access_token, hash_password, verify_password
from app.modules.auth import service
from app.modules.auth.models import Role, User
from app.modules.auth.schemas import (
    ChangePasswordRequest,
    RegisterRequest,
    TokenOut,
    UserOut,
)
from app.modules.patients import service as patient_service
from app.modules.patients.models import Patient


# Authentication API router.
# Handles patient registration, login, profile retrieval,
# and password management.
router = APIRouter(prefix="/auth", tags=["auth"])


# Generic login error message to avoid revealing whether
# an email address exists or an account is temporarily locked.
_BAD_LOGIN = "Incorrect email or password, or account temporarily locked"


def _user_out(db: Session, user: User) -> UserOut:
    """
    Converts the database User model into the UserOut response.

    For patient accounts, retrieves the linked patient ID.
    For doctor accounts, patient_id remains None.
    """
    pid = (
        db.scalar(select(Patient.id).where(Patient.user_id == user.id))
        if user.role == Role.PATIENT
        else None
    )

    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        patient_id=pid,
    )


@router.post(
    "/register",
    response_model=UserOut,
    status_code=status.HTTP_201_CREATED,
)
def register_patient(
    body: RegisterRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """
    Registers a new patient account.

    Registration workflow:
    1. Checks whether the email is already registered.
    2. Creates a patient user account.
    3. Creates a linked patient medical record.
    4. Records the registration event in the audit log.
    5. Commits the database transaction.

    Doctor accounts cannot be created through self-registration.
    """

    # Prevent duplicate email registration.
    if service.get_user_by_email(db, body.email):
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Email already registered",
        )

    try:
        # Create the user account with the PATIENT role.
        user = service.create_user(
            db,
            email=body.email,
            password=body.password,
            full_name=body.full_name,
            role=Role.PATIENT,
        )

        # Create the corresponding patient record and link it
        # to the newly created user account.
        patient_service.create_patient(
            db,
            full_name=body.full_name,
            date_of_birth=body.date_of_birth,
            sex=body.sex,
            medical_record_number=None,
            user_id=user.id,
            created_by=user.id,
        )

        # Record successful registration for audit tracking.
        audit(
            db,
            request,
            user.id,
            "auth.register",
            "user",
            user.id,
        )

        # Save user, patient record, and audit event together.
        db.commit()

    except IntegrityError:
        # Roll back the transaction if a database constraint fails.
        db.rollback()

        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Email already registered",
        )

    return _user_out(db, user)


@router.post("/login", response_model=TokenOut)
def login(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
):
    """
    Authenticates a user and generates an access token.

    Workflow:
    1. Validates the submitted email and password.
    2. Records the login outcome in the audit log.
    3. Rejects invalid or temporarily locked accounts.
    4. Generates a JWT access token for authenticated users.
    """

    # Authenticate the user through the authentication service.
    user, outcome = service.authenticate(
        db,
        form.username,
        form.password,
        settings,
    )

    # Record both successful and unsuccessful login attempts.
    audit(
        db,
        request,
        user.id if user else None,
        "auth.login" if user else "auth.login_failed",
        "user",
        user.id if user else None,
        None if user else {"reason": outcome},
    )

    db.commit()

    # Reject authentication when credentials are invalid
    # or the account is temporarily locked.
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            _BAD_LOGIN,
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Generate a signed JWT access token containing
    # the authenticated user's ID and role.
    token, expires_in = create_access_token(
        user.id,
        user.role.value,
        settings,
    )

    return TokenOut(
        access_token=token,
        expires_in=expires_in,
        role=user.role,
        user_id=user.id,
    )


@router.get("/me", response_model=UserOut)
def me(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Retrieves the profile of the currently authenticated user.

    The current user is identified through the access token
    and validated by the get_current_user dependency.
    """

    return _user_out(db, user)


@router.post(
    "/change-password",
    status_code=status.HTTP_204_NO_CONTENT,
)
def change_password(
    body: ChangePasswordRequest,
    request: Request,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Changes the password of the authenticated user.

    Workflow:
    1. Verifies the current password.
    2. Hashes and stores the new password.
    3. Updates password_changed_at to invalidate
       previously issued access tokens.
    4. Records the password change in the audit log.
    5. Commits the database transaction.
    """

    # Verify the current password before allowing a change.
    if not verify_password(user.password_hash, body.current_password):
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "Current password is incorrect",
        )

    # Hash the new password before storing it.
    user.password_hash = hash_password(body.new_password)

    # Update the password timestamp to invalidate
    # previously issued tokens.
    user.password_changed_at = utcnow()

    # Record the password change in the audit log.
    audit(
        db,
        request,
        user.id,
        "auth.password_change",
        "user",
        user.id,
    )

    # Persist the password update and audit event.
    db.commit()
