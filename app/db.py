from datetime import datetime, timezone

from sqlalchemy import ForeignKey, Index, Text, event, inspect, text
from sqlalchemy.schema import CreateIndex
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings


def enable_sqlite_foreign_keys(sync_engine) -> None:
    @event.listens_for(sync_engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


engine = create_async_engine(f"sqlite+aiosqlite:///{settings.storage_dir}/chat.db")
enable_sqlite_foreign_keys(engine.sync_engine)
SessionLocal = async_sessionmaker(engine, expire_on_commit=False)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class ChatSession(Base):
    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(default="New chat")
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    pinned: Mapped[bool] = mapped_column(default=False)

    messages: Mapped[list["Message"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Message.id",
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        # The single-column index is ordered by rowid within a session. The second
        # index can find the newest timestamp, but using it to replay a chat by id
        # makes SQLite sort all of the (potentially large) contexts into a temp tree.
        Index("ix_messages_session", "session_id"),
        Index("ix_messages_session_created", "session_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("sessions.id", ondelete="CASCADE"))
    role: Mapped[str]  # 'user' | 'assistant'
    created_at: Mapped[datetime] = mapped_column(default=utc_now)
    # JSON list of what the model saw after the query, replayed as history (agent_loop).
    context: Mapped[str | None] = mapped_column(Text, default=None)

    session: Mapped["ChatSession"] = relationship(back_populates="messages")
    blocks: Mapped[list["Block"]] = relationship(
        back_populates="message",
        cascade="all, delete-orphan",
        order_by="Block.position",
    )


class Block(Base):
    __tablename__ = "blocks"
    __table_args__ = (Index("ix_blocks_message_position", "message_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"))
    type: Mapped[str]  # 'thought' | 'tool' | 'answer' | 'user-query'
    content: Mapped[str] = mapped_column(Text)  # tool -> json {names, args, results: [{status, hits, error?}] by call index}
    position: Mapped[int]

    message: Mapped["Message"] = relationship(back_populates="blocks")


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # create_all adds no column to an existing table, and there is no migration tool yet.
        added = {
            ("messages", "context"): "TEXT",
            ("sessions", "pinned"): "BOOLEAN NOT NULL DEFAULT 0",
        }
        for (table, column), ddl in added.items():
            columns = await conn.run_sync(
                lambda sync: {c["name"] for c in inspect(sync).get_columns(table)}
            )
            if column not in columns:
                await conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))
        # create_all also skips indexes on pre-existing tables. Upgrade in place;
        # IF NOT EXISTS keeps subsequent starts cheap.
        for table in (Message.__table__, Block.__table__):
            for index in table.indexes:
                await conn.execute(CreateIndex(index, if_not_exists=True))
