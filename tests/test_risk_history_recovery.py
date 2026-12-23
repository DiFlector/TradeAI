from datetime import datetime, timedelta, timezone
import io
import json
import zipfile

import pytest
from tradeai_backend.risk_history_recovery import archive_max_bid, RecoveryUnavailable, recovery_chain


def archive(rows):
    out = io.BytesIO()
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('book.data', '\n'.join(json.dumps(x) for x in rows))
    return out.getvalue()


def book(t, kind, bid, seq):
    return {'topic': 'orderbook.200.LINKUSDT', 'ts': int(t.timestamp() * 1000), 'type': kind,
            'data': {'s': 'LINKUSDT', 'b': [[str(bid), '1']], 'u': seq, 'seq': seq}}


def test_archive_recovers_peak_and_rejects_missing_coverage():
    t = datetime(2026, 12, 18, 2, tzinfo=timezone.utc)
    rows = [book(t, 'snapshot', 7, 1), book(t + timedelta(seconds=60), 'delta', 8, 2),
            book(t + timedelta(seconds=120), 'delta', 7.5, 3)]
    assert archive_max_bid(archive(rows), 'LINKUSDT', t + timedelta(seconds=10), t + timedelta(seconds=110)) == 8
    with pytest.raises(RecoveryUnavailable):
        archive_max_bid(archive(rows[:1]), 'LINKUSDT', t + timedelta(seconds=10), t + timedelta(seconds=400))
    with pytest.raises(RecoveryUnavailable):
        archive_max_bid(archive(rows[1:]), 'LINKUSDT', t, t + timedelta(seconds=100))
    with pytest.raises(RecoveryUnavailable):
        archive_max_bid(archive([rows[0], book(t + timedelta(seconds=600), 'delta', 7, 2)]),
                        'LINKUSDT', t + timedelta(seconds=1), t + timedelta(seconds=500))


def test_chain_identifies_one_gap_and_rejects_state_change():
    t = datetime(2026, 12, 18, 2, tzinfo=timezone.utc)
    samples = [{'observed_at': t + timedelta(seconds=n), 'equity_quote': 200, 'source_details': {'source': 'freqtrade_dry_run_and_bybit_public_bid', 'state_fingerprint': 's', 'config_fingerprint': 'c', 'pairs': ['LINK/USDT'], 'pending_buy_quote': 0, 'fee_rate': .001}} for n in (0, 600, 630)]
    assert recovery_chain(samples, t, t + timedelta(seconds=630))[0:2] == (t, t + timedelta(seconds=600))
    samples[-1]['source_details'] = {**samples[-1]['source_details'], 'state_fingerprint': 'closed', 'pairs': []}
    assert recovery_chain(samples, t, t + timedelta(seconds=630))[0:2] == (t, t + timedelta(seconds=600))
    samples[-1]['source_details'] = {**samples[-1]['source_details'], 'config_fingerprint': 'other'}
    with pytest.raises(RecoveryUnavailable):
        recovery_chain(samples, t, t + timedelta(seconds=630))


def test_recovery_reconciles_then_persists_archive_peak(monkeypatch):
    from contextlib import contextmanager
    from decimal import Decimal
    from tradeai_backend import risk_history_recovery as recovery

    now = datetime.now(timezone.utc)
    t = now - timedelta(seconds=650)
    if t.date() != now.date():
        pytest.skip('Тест не пересекает границу UTC')
    end = t + timedelta(seconds=630)
    details = {'source': 'freqtrade_dry_run_and_bybit_public_bid', 'state_fingerprint': 's',
               'config_fingerprint': 'c', 'pairs': ['LINK/USDT'], 'pending_buy_quote': 0, 'fee_rate': .001}
    samples = [{'observed_at': t + timedelta(seconds=n), 'equity_quote': Decimal('199.0'),
                'source_details': details} for n in (0, 600, 630)]
    boundary = datetime.combine(now.astimezone(recovery.ZoneInfo('Europe/Moscow')).date(), datetime.min.time(),
                                tzinfo=recovery.ZoneInfo('Europe/Moscow')).astimezone(timezone.utc)
    baseline = {'id': 1, 'coverage_end': t, 'daily_boundary_utc': boundary, 'daily_equity': 200,
                'peak_equity': 200, 'continuous_history_verified': False, 'daily_baseline_verified': True,
                'evidence': {'continuity_gap_detected_at': end.isoformat()}}
    data = archive([book(t - timedelta(seconds=1), 'snapshot', 7, 1)] +
                   [book(t + timedelta(seconds=n), 'delta', 8, i + 2) for i, n in enumerate((100, 200, 300, 400, 500, 600, 700))])

    class Result:
        def __init__(self, value): self.value = value
        def mappings(self): return self
        def first(self): return self.value
        def all(self): return self.value
        def scalar_one(self): return self.value
        def __iter__(self): return iter(self.value)

    class Engine:
        updated = None
        @contextmanager
        def connect(self): yield self
        @contextmanager
        def begin(self): yield self
        def execute(self, query, values=None):
            q = str(query)
            if 'FOR UPDATE' in q: return Result({'coverage_end': t, 'continuous_history_verified': False})
            if q.lstrip().startswith('UPDATE'):
                self.updated = values
                return Result(None)
            if 'dry_run_equity_baselines' in q: return Result(baseline)
            if 'dry_run_equity_samples' in q: return Result(samples)
            if 'freqtrade.trades' in q: return Result([{'pair': 'LINK/USDT', 'amount': 1}])
            if 'freqtrade.orders' in q: return Result(0)
            if 'dry_run_risk_contexts' in q: return Result({'equity_quote': Decimal('199.0'), 'spreads': {'LINK/USDT': {'bid': '7'}}, 'state_fingerprint': 's', 'config_fingerprint': 'c'})
            raise AssertionError(q)

    class Response:
        status_code = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def iter_bytes(self): yield data
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def stream(self, *args): return Response()

    monkeypatch.setattr(recovery.httpx, 'Client', Client)
    engine = Engine()
    assert recovery.attempt_recovery(engine)
    assert engine.updated['peak'] > 200 - Decimal('0.01')
    assert engine.updated['end'] == end
    assert json.loads(engine.updated['evidence'])['recovery_max_bid'] == '8.0'
