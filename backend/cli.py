import argparse
import getpass
import sys
from backend.database import SessionLocal, init_db
from backend.models.user import AccountStatus, User, UserRole
from backend.security.authentication import hash_password
from backend.security.encryption import write_audit_log


def create_admin(email: str, full_name: str, password: str | None = None) -> None:
    init_db()
    if not password:
        password = getpass.getpass("Admin password (min 12 chars): ")
        confirm = getpass.getpass("Confirm password: ")
        if password != confirm:
            print("Error: passwords do not match.", file=sys.stderr)
            sys.exit(1)

    if len(password) < 12:
        print("Error: administrator password must be at least 12 characters.", file=sys.stderr)
        sys.exit(1)

    db = SessionLocal()
    try:
        normalized = email.lower().strip()
        if db.query(User).filter(User.email == normalized).first():
            print(f"Error: user '{normalized}' already exists.", file=sys.stderr)
            sys.exit(1)

        admin = User(
            email=normalized,
            full_name=full_name.strip(),
            password_hash=hash_password(password),
            role=UserRole.ADMIN,
            status=AccountStatus.ACTIVE,
            is_verified=True,
        )
        db.add(admin)
        db.commit()
        db.refresh(admin)

        write_audit_log(
            db,
            action="admin.bootstrapped_cli",
            actor_user_id=admin.id,
            actor_role=UserRole.ADMIN.value,
            resource_type="user",
            resource_id=admin.id,
        )
        print(f"Administrator account created for {normalized}.")
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VeriLens Forensics CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_admin = sub.add_parser("create-admin", help="Bootstrap an administrator account")
    p_admin.add_argument("--email", required=True)
    p_admin.add_argument("--name", required=True)
    args = parser.parse_args()

    if args.command == "create-admin":
        create_admin(email=args.email, full_name=args.name)