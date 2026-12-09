"""Issue staff invitations and deactivate staff accounts from a trusted shell."""
import argparse
import hashlib
import secrets
from datetime import datetime, timedelta

from sqlalchemy import select

from database.database import (
    STAFF_SLOT_NAMES, AuthSession, StaffInvite, StaffInviteSlot, StaffMembership,
    User, create_tables, get_session,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['invite', 'deactivate'])
    parser.add_argument('bank', help='Stable bank identifier')
    parser.add_argument('email', help='Employee email address')
    parser.add_argument('--slot', type=str.upper, choices=STAFF_SLOT_NAMES, help='Named seat for a new invitation')
    args = parser.parse_args()
    bank, email = args.bank.strip().casefold(), args.email.strip().casefold()
    if not bank or len(bank) > 80 or '@' not in email or len(email) > 254:
        parser.error('Enter a valid bank identifier and work email.')
    create_tables()
    with get_session() as db:
        user = db.scalar(select(User).where(User.email == email))
        if args.action == 'invite':
            if args.slot is None:
                parser.error('Specify a named seat with --slot.')
            if user is not None:
                parser.error('An account already uses this email.')
            slot = STAFF_SLOT_NAMES.index(args.slot) + 1
            if db.query(StaffMembership).filter_by(bank=bank, slot=slot).first():
                parser.error('This seat is already assigned. Choose a free seat.')
            token = f'{args.slot}-{secrets.token_urlsafe(32)}'
            token_hash = hashlib.sha256(token.encode()).hexdigest()
            pending = db.query(StaffInvite).join(StaffInviteSlot).filter(
                StaffInvite.bank == bank, StaffInvite.used_at.is_(None), StaffInviteSlot.slot == slot
            )
            for invite in pending:
                invite.used_at = datetime.utcnow()
            db.add(StaffInvite(token_hash=token_hash,
                               bank=bank, email=email,
                               expires_at=datetime.utcnow() + timedelta(hours=24)))
            db.flush()
            db.add(StaffInviteSlot(token_hash=token_hash, slot=slot))
            db.commit()
            print('One-time invitation (expires in 24 hours):', token)
            return
        membership = db.get(StaffMembership, user.id) if user else None
        if membership is None or membership.bank != bank or membership.slot is None:
            parser.error('No active staff account matches this bank and email.')
        membership.slot = None
        db.query(AuthSession).filter_by(user_id=user.id).delete()
        db.commit()
        print('Staff access revoked. The account slot is available again.')


if __name__ == '__main__':
    main()
