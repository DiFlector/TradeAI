ALTER TABLE freqtrade.ai_signal_consumptions
    ADD COLUMN IF NOT EXISTS reconciliation_status TEXT NOT NULL DEFAULT 'claimed',
    ADD COLUMN IF NOT EXISTS trade_id BIGINT,
    ADD COLUMN IF NOT EXISTS reconciled_at TIMESTAMPTZ;
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ai_signal_reconciliation_status_check'
                   AND conrelid = 'freqtrade.ai_signal_consumptions'::regclass) THEN
        ALTER TABLE freqtrade.ai_signal_consumptions ADD CONSTRAINT ai_signal_reconciliation_status_check
        CHECK (reconciliation_status IN ('claimed', 'matched', 'unresolved'));
    END IF;
END $$;
GRANT UPDATE ON freqtrade.ai_signal_consumptions TO :"freqtrade_user";
