import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import Block, ChatSession, Message, engine, init_db


@pytest_asyncio.fixture
async def app_engine():
    # conftest redirects storage before import. Exercise the app's own connection
    # listener rather than installing one on a separate test engine.
    try:
        await init_db()
        yield engine
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_foreign_keys_are_enabled_on_each_connection(app_engine):
    # Hold the first connection so the pool cannot hand it right back.
    async with app_engine.connect() as first, app_engine.connect() as second:
        for connection in (first, second):
            assert await connection.scalar(text("PRAGMA foreign_keys")) == 1


@pytest.mark.asyncio
async def test_sqlite_cascades_session_delete_through_messages_to_blocks(app_engine):
    def chat_with_message(content: str) -> ChatSession:
        block = Block(type="user-query", content=content, position=0)
        return ChatSession(messages=[Message(role="user", blocks=[block])])

    async with AsyncSession(app_engine) as db:
        removed = chat_with_message("remove")
        kept = chat_with_message("keep")
        db.add_all([removed, kept])
        await db.flush()
        message_ids = [chat.messages[0].id for chat in (removed, kept)]
        block_ids = [chat.messages[0].blocks[0].id for chat in (removed, kept)]

        # A table DELETE cannot use the ORM's delete-orphan cascade or the API's
        # explicit child cleanup. Both foreign keys must do their own work.
        await db.execute(delete(ChatSession.__table__).where(ChatSession.id == removed.id))

        messages = select(Message.session_id).where(Message.id.in_(message_ids))
        blocks = select(Block.message_id).where(Block.id.in_(block_ids))
        assert (await db.scalars(messages)).all() == [kept.id]
        assert (await db.scalars(blocks)).all() == [kept.messages[0].id]
