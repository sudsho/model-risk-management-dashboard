"""initial schema

Revision ID: 001
Revises:
Create Date: 2024-04-03 22:00:00
"""
from alembic import op

from src.mrm.store import Base

revision = "001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind)


def downgrade() -> None:
    bind = op.get_bind()
    Base.metadata.drop_all(bind)
