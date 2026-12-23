from tradeai_shared.news_event_policy import NewsEvent, evaluate_news_event, resolve_news_event_decisions, supports_virtual_exit


def event(**changes):
    data = dict(symbol="ETH/USDT", event="hack", claim="reported", relation="direct", importance="high",
                evidence_quote="Exchange confirms ETH worth $400 million was stolen in a hack.",
                reason="Биржа сообщает о взломе")
    data.update(changes)
    return NewsEvent(**data)


def decide(item, title=None):
    return evaluate_news_event(item, title=title or item.evidence_quote, summary="", allowed_symbols={"ETH/USDT", "BTC/USDT"})


def test_reported_specific_high_impact_hack_can_block_and_exit():
    risk = decide(event())
    assert risk.action == "negative_reported" and supports_virtual_exit(risk, title=event().evidence_quote, summary="")


def test_possible_negative_blocks_entries_but_is_not_a_confirmed_exit():
    text = "Exchange says ETH could have been stolen in a hack."
    assert decide(event(claim="reported", evidence_quote=text)).action == "negative_possible"
    possible_sale = "Metaplanet opens door to sell 15% of bitcoin holdings"
    assert decide(event(symbol="BTC/USDT", event="asset_sale", evidence_quote=possible_sale)).action == "negative_possible"
    hypothetical = "Analyst says ETH will be hacked in a future attack."
    assert decide(event(evidence_quote=hypothetical)).action == "negative_possible"


def test_denial_and_invented_or_contradictory_evidence_never_force_exit():
    denied = "Exchange says the ETH hack reports are false."
    assert decide(event(claim="denied", evidence_quote=denied)).action == "denied"
    assert decide(event(evidence_quote=denied)).action == "uncertain"
    assert decide(event(), title="ETH is working normally").action == "uncertain"
    wrong = "SEC approves a spot ETF for Ethereum."
    assert decide(event(event="asset_sale", evidence_quote=wrong)).action == "uncertain"
    trimmed = event(evidence_quote="ETH was stolen in a hack")
    assert decide(trimmed, title="Reports that ETH was stolen in a hack are false.").action == "uncertain"
    assert decide(trimmed, title="Exchange says ETH was stolen in a hack could be a rumour.").action == "negative_possible"
    assert decide(event(reason="Сообщение о взломе ложно")).action == "uncertain"


def test_unrelated_or_indirect_assets_do_not_generate_trade_action():
    assert decide(event(symbol="BTC/USDT")).action == "uncertain"
    assert decide(event(relation="indirect")).action == "none"
    assert decide(event(symbol="UNKNOWN/USDT")).action == "none"
    assert decide(event(relation="none")).action == "uncertain"
    assert decide(event(relation="none", importance="low")).action == "none"
    bch = "Bitcoin Cash was stolen in a hack."
    assert decide(event(symbol="BTC/USDT", evidence_quote=bch)).action == "uncertain"


def test_positive_event_requires_spot_and_only_requests_recheck():
    text = "SEC approves a spot ETF for Ethereum."
    assert decide(event(event="etf_approval", evidence_quote=text)).action == "positive"
    derivative = "Exchange announces Ethereum perpetual futures listing."
    assert decide(event(event="spot_listing", evidence_quote=derivative)).action == "uncertain"


def test_sale_and_derivative_delisting_never_force_virtual_exit():
    sale = "Company sold 100 BTC in a completed asset sale."
    risk = decide(event(symbol="BTC/USDT", event="asset_sale", evidence_quote=sale))
    assert risk.action == "negative_reported" and not supports_virtual_exit(risk, title=sale, summary="")
    derivatives = "Exchange delisted BTC perpetual futures."
    risk = decide(event(symbol="BTC/USDT", event="delisting", evidence_quote=derivatives))
    assert risk.action == "negative_reported" and not supports_virtual_exit(risk, title=derivatives, summary="")
    hack = decide(event())
    assert not supports_virtual_exit(hack, title=event().evidence_quote, summary="Affected futures market")


def test_non_high_or_unclassified_event_cannot_close_a_position():
    moderate = decide(event(importance="medium"))
    assert moderate.action == "uncertain"
    assert not supports_virtual_exit(moderate, title=event().evidence_quote, summary="")
    assert decide(event(importance="low")).action == "none"
    unclassified = decide(event(event="other"))
    assert unclassified.action == "uncertain"
    assert not supports_virtual_exit(unclassified, title=event().evidence_quote, summary="")


def test_unclassified_high_event_with_negative_title_blocks_without_exit():
    sale = "Metaplanet drops 100K Bitcoin target, may sell about 15% of holdings"
    risk = decide(event(symbol="BTC/USDT", event="market_move", evidence_quote=sale))
    assert risk.action == "uncertain"
    assert not supports_virtual_exit(risk, title=sale, summary="")
    price = "Bitcoin price falls five percent today."
    assert decide(event(symbol="BTC/USDT", event="market_move", evidence_quote=price)).action == "none"


def test_contradictory_qwen_events_do_not_force_exit_or_recheck():
    negative = decide(event())
    positive = decide(event(event="etf_approval", evidence_quote="SEC approves a spot ETF for Ethereum."))
    assert resolve_news_event_decisions([negative, positive])[0].action == "uncertain"
    possible = decide(event(claim="possible"))
    assert resolve_news_event_decisions([negative, possible])[0].action == "negative_possible"


def test_quantum_security_update_does_not_invent_a_hack_but_real_risk_stays_blocked():
    btc_title = "Espresso reveals ‘quantum-safe’ Bitcoin method behind unusual mainnet transaction"
    btc_summary = "Espresso Systems said it sent the quantum-safe Bitcoin transaction."
    invented = event(symbol="BTC/USDT", evidence_quote=btc_title)
    result = evaluate_news_event(invented, title=btc_title, summary=btc_summary, allowed_symbols={"BTC/USDT"})
    assert result.action == "none" and not supports_virtual_exit(result, title=btc_title, summary=btc_summary)
    xrp = "Ripple prepares to make XRP quantum-safe with a security upgrade."
    result = evaluate_news_event(event(symbol="XRP/USDT", evidence_quote=xrp), title=xrp, summary="",
                                 allowed_symbols={"XRP/USDT"})
    assert result.action == "none"
    for update in ("The exchange reported that funds were stolen.", "A vulnerability was exploited.",
                   "There are concerns about attacks.", "Reported attack was denied.",
                   "The method is not quantum-safe.", "There may be a bug.",
                   "Customers report withdrawals."):
        result = evaluate_news_event(invented, title=btc_title, summary=update, allowed_symbols={"BTC/USDT"})
        assert result.action == "uncertain"
        assert not supports_virtual_exit(result, title=btc_title, summary=update)
