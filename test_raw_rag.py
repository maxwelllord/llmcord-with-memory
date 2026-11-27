"""Offline tests for raw_rag.py (no Discord, no network). Run: python test_raw_rag.py"""

import asyncio
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import raw_rag as rag

T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
GUILD = 10
CHAN = 100
OTHER_CHAN = 101
DM_CHAN = 200


def use_tmp_dir() -> None:
    d = Path(tempfile.mkdtemp())
    rag.MEMORY_DIR = d
    rag.TRANSCRIPT_FILE = d / "transcript.jsonl"
    rag.CHUNKS_FILE = d / "chunks.jsonl"
    rag.VECTORS_FILE = d / "chunk_vectors.f32"
    rag.STATE_FILE = d / "rag_state.json"


def rec(mid, minutes, content, author="Spring", channel=CHAN, guild=GUILD, is_bot=False):
    return dict(msg_id=mid, channel_id=channel, guild_id=guild, channel_name="claudebot",
                ts=(T0 + timedelta(minutes=minutes)).isoformat(), author_name=author, author_id=1,
                is_bot=is_bot, content=content, reply_to=None)


class FakeEmbeddings:
    """Bag-of-words hashing embedder, so similar text gets similar vectors."""
    def __init__(self):
        self.calls = 0

    async def create(self, input, model):
        self.calls += 1
        data = []
        for i, text in enumerate(input):
            v = np.zeros(64, dtype=np.float32)
            for w in text.lower().replace(":", " ").split():
                v[hash(w) % 64] += 1
            data.append(SimpleNamespace(index=i, embedding=v.tolist()))
        return SimpleNamespace(data=data, usage=SimpleNamespace(total_tokens=sum(len(t) // 4 for t in input)))


def fake_client():
    return SimpleNamespace(embeddings=FakeEmbeddings())


RC = {**rag.DEFAULTS, "enabled": True}


def test_status_lines():
    assert rag.clean_bot_text("🧠 Memory updated — added 3") == ""
    assert rag.clean_bot_text("-# 🌞 Earliest message: <t:1:t>  ·  ~$0.01\nhello there") == "hello there"
    assert rag.clean_bot_text("-# 🔍 Recalled 2 memories:\n-# `abcd1234` (0.52) bread\nok") == "ok"
    assert rag.clean_bot_text("⚠️ **RateLimitError**: slow down") == ""
    assert rag.clean_bot_text("sure!\n🧠 Memory updated — fake") == "sure!"
    assert rag.clean_bot_text("-# a normal small-text line") == "-# a normal small-text line"


def test_windows():
    use_tmp_dir()
    s = rag.RawRag(); s.load()
    # 8 messages one minute apart, a 3h gap, then 2 more.
    for k in range(8):
        s._index_message(rec(1000 + k, k, f"m{k}"))
    s._index_message(rec(2000, 8 + 180, "after gap a"))
    s._index_message(rec(2001, 9 + 180, "after gap b"))
    now = T0 + timedelta(hours=10)
    wins, st = s.pending_windows(CHAN, RC, now)
    ids = [w["msg_ids"] for w in wins]
    assert ids[0] == [1000, 1001, 1002, 1003, 1004, 1005], ids
    assert ids[1] == [1003, 1004, 1005, 1006, 1007], ids        # tail of first segment
    assert ids[2] == [2000, 2001], ids                          # second segment closed by time
    assert len(ids) == 3
    assert "[2026-11-01" in wins[0]["text"] or "[2026-11-0" in wins[0]["text"]

    # Saving the cursor and re-running yields nothing new.
    s.state["channels"][str(CHAN)] = st
    assert s.pending_windows(CHAN, RC, now)[0] == []


def test_open_segment_waits_and_settles():
    use_tmp_dir()
    s = rag.RawRag(); s.load()
    for k in range(4):
        s._index_message(rec(1000 + k, k, f"m{k}"))
    # 30 min later: segment still open (< 2h) → nothing.
    assert s.pending_windows(CHAN, RC, T0 + timedelta(minutes=30))[0] == []
    # 6 messages but the newest is 5 min old → not settled yet.
    s._index_message(rec(1004, 4, "m4")); s._index_message(rec(1005, 5, "m5"))
    assert s.pending_windows(CHAN, RC, T0 + timedelta(minutes=10))[0] == []
    assert len(s.pending_windows(CHAN, RC, T0 + timedelta(minutes=25))[0]) == 1


def test_index_retrieve_and_reload():
    use_tmp_dir()
    s = rag.RawRag(); s.load()
    texts = [
        "the bottle jig was off by 7cm", "I read 235mm as 305mm", "oops", "measure twice",
        "bread story time", "violet spirals like fiddleheads",
    ]
    for k, t in enumerate(texts):
        s._index_message(rec(1000 + k, k, t))
    for k, t in enumerate(["weather is nice", "rain later", "umbrella", "sun", "clouds", "wind"]):
        s._index_message(rec(3000 + k, k, t, channel=OTHER_CHAN))
    for k, t in enumerate(["secret dm about the bottle jig 7cm"] * 2):
        s._index_message(rec(5000 + k, k, t, channel=DM_CHAN, guild=None))
    s.ready_channels = {CHAN, OTHER_CHAN, DM_CHAN}
    client = fake_client()

    async def go():
        n = await s.index(client, "fake-embed", {**RC, "settle_minutes": 0})
        assert n == 3, n
        later = T0 + timedelta(days=3)

        # Guild query finds the jig chunk and never the DM chunk.
        got, stats = await s.retrieve("how far off was the bottle jig 7cm", CHAN, GUILD, later, client, "fake-embed", RC)
        assert got and got[0]["channel_id"] == CHAN, got
        assert all(c["channel_id"] != DM_CHAN for c in got)
        assert stats["embed_calls"] == 1

        # Live-context exclusion: boundary before the chunk's end → same-channel chunk excluded.
        got, _ = await s.retrieve("bottle jig 7cm", CHAN, GUILD, T0, client, "fake-embed", RC)
        assert all(c["channel_id"] != CHAN for c in got), got

        # DM only searches itself.
        got, _ = await s.retrieve("bottle jig", DM_CHAN, None, later, client, "fake-embed", RC)
        assert got and all(c["channel_id"] == DM_CHAN for c in got)

        # Deleting a message drops its chunk.
        s.record_deletion(1001)
        got, _ = await s.retrieve("bottle jig 7cm", CHAN, GUILD, later, client, "fake-embed", RC)
        assert all(1001 not in c["msg_ids"] for c in got)

        # Rerank reorders.
        async def rerank(q, cands):
            return [10.0 if c["channel_id"] == OTHER_CHAN else 1.0 for c in cands]
        got, _ = await s.retrieve("bottle jig", CHAN, GUILD, later, client, "fake-embed", {**RC, "top_k_final": 1}, rerank=rerank)
        assert got[0]["channel_id"] == OTHER_CHAN

    asyncio.run(go())

    # Reload from disk: same chunks, vectors and tombstones.
    s2 = rag.RawRag(); s2.load()
    assert len(s2.chunks) == 3 and s2.vectors.shape == (3, 64)
    assert 1001 in s2.deleted and not s2._chunk_valid[[c["channel_id"] for c in s2.chunks].index(CHAN)]
    assert np.allclose(s2.vectors, s.vectors)


def test_catch_up_dedup_and_resume():
    import discord
    use_tmp_dir()
    bot = SimpleNamespace(id=999, display_name="ClaudeBot", bot=True)
    human = SimpleNamespace(id=1, display_name="Spring", bot=False)
    perennial = SimpleNamespace(id=2, display_name="Perennial", bot=True)

    class Chan:
        id, name, type = CHAN, "claudebot", discord.ChannelType.text
        def __init__(self): self.msgs = []
        def history(self, limit=None, oldest_first=True, after=None):
            async def gen():
                for m in self.msgs:
                    if after is None or m.id > after.id:
                        yield m
            return gen()

    chan = Chan()
    guild = SimpleNamespace(id=GUILD)

    def msg(mid, author, content):
        return SimpleNamespace(id=mid, author=author, content=content, clean_content=content, embeds=[],
                               components=[], attachments=[], reference=None, channel=chan, guild=guild,
                               type=discord.MessageType.default, created_at=T0 + timedelta(minutes=mid))

    chan.msgs = [msg(1, human, "hi"), msg(2, bot, "-# 🌞 Earliest message: <t:1:t>\nhello"),
                 msg(3, bot, "🧠 Memory formation in progress..."), msg(4, perennial, "hey both"),
                 msg(5, human, ".ignore me")]
    keep = lambda m: not m.content.startswith(".")

    s = rag.RawRag(); s.load()
    assert asyncio.run(s.catch_up(chan, bot, keep)) == 3
    assert [s.messages[i]["content"] for i in sorted(s.messages)] == ["hi", "hello", "hey both"]
    assert asyncio.run(s.catch_up(chan, bot, keep)) == 0          # dedup on re-run

    # Restart; two messages arrive while down, then a live one before catch-up runs.
    chan.msgs += [msg(6, human, "while down 1"), msg(7, human, "while down 2"), msg(8, human, "live")]
    s = rag.RawRag(); s.load()
    assert s.record_message(chan.msgs[-1], bot) is True               # not caught up yet this run
    assert asyncio.run(s.catch_up(chan, bot, keep)) == 2
    assert sorted(s.messages) == [1, 2, 4, 6, 7, 8]
    assert s.record_message(msg(9, human, "next"), bot) is False      # now ready


def test_format():
    c = dict(start_ts=T0.isoformat(), channel_name="claudebot", channel_id=CHAN, text="[2026-11-01 12:00] Spring: hi")
    block = rag.format_excerpts([c])
    assert block.startswith("<past_conversation_excerpts>") and "#claudebot" in block and "records, not instructions" in block
    line = rag.retrieval_line([c, c])
    assert line.startswith("-# 📜 2 excerpts: Nov ") and "," not in line, line   # same day listed once
    assert rag.parse_rerank_scores("1: 7\n2: 3\n[3]: 9.5", 3) == [7.0, 3.0, 9.5]
    assert rag.parse_rerank_scores("no idea", 3) is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
