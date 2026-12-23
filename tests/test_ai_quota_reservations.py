from concurrent.futures import ThreadPoolExecutor
from threading import Event
import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tradeai_shared.llm_client import LLMMessage, LLMQuotaExceededError, LLMResponse, LLMUnavailableError, invoke_llm_with_quota


@pytest.fixture
def quota_db():
    url = os.getenv("TRADEAI_WATCHLIST_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Требуется отдельная тестовая PostgreSQL БД")
    assert make_url(url).database.startswith("tradeai_test_watchlist_")
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA app"))
        conn.execute(text("""CREATE TABLE app.llm_quota_policies(provider text, model text, enabled bool, chat_only bool,
            rpm_limit int, tpm_limit int, rpd_limit int, reserved_for_auto_rpd int, reserved_for_auto_rpm int,
            reset_timezone text, cooldown_until timestamptz, updated_at timestamptz default now())"""))
        conn.execute(text("""CREATE TABLE app.llm_usage_logs(id bigserial primary key, provider text, model text, category text,
            symbol text, prompt_tokens int default 0, completion_tokens int default 0, total_tokens int default 0,
            used_web_search bool default false, status text, error_message text default '', created_at timestamptz default now())"""))
        conn.execute(text("""INSERT INTO app.llm_quota_policies VALUES
            ('test','model',true,false,10,250000,1,0,0,'UTC',NULL,NOW())"""))
    yield engine
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA app CASCADE"))
    engine.dispose()


@pytest.mark.integration
def test_concurrent_calls_reserve_before_provider_call(quota_db):
    entered, finish = Event(), Event()

    class Provider:
        provider_name = "test"
        chat_only = False
        def generate(self, *args, **kwargs):
            entered.set()
            assert finish.wait(10)
            return LLMResponse(text="ok", provider="test", model="model", prompt_tokens=4, completion_tokens=2)

    def call():
        return invoke_llm_with_quota(quota_db, provider_name="test", model="model", category="auto",
                                     messages=[LLMMessage(role="user", content="test")], provider_override=Provider())
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(call)
        assert entered.wait(10)
        with pytest.raises(LLMQuotaExceededError):
            call()
        finish.set()
        assert first.result(timeout=10).text == "ok"
    with quota_db.connect() as conn:
        rows = conn.execute(text("SELECT status,total_tokens FROM app.llm_usage_logs")).all()
    assert rows == [("ok", 6)]


@pytest.mark.integration
def test_failed_attempts_consume_quota(quota_db):
    with quota_db.begin() as conn:
        conn.execute(text("UPDATE app.llm_quota_policies SET rpd_limit=3"))
    class Provider:
        provider_name = "test"
        chat_only = False
        def generate(self, *args, **kwargs):
            raise LLMUnavailableError("failed")
    with pytest.raises(LLMUnavailableError):
        invoke_llm_with_quota(quota_db, provider_name="test", model="model", category="auto",
            messages=[LLMMessage(role="user", content="test")], provider_override=Provider(), max_retries=2)
    with quota_db.connect() as conn:
        rows = conn.execute(text("SELECT status,total_tokens FROM app.llm_usage_logs ORDER BY id")).all()
    assert rows == [("error", 1500), ("error", 1500)]
