from calltrace.values import runs, norm, said
from calltrace.pipeline import trace_check
def test_spoken_numbers():
    assert runs("a hundred and six dollars") == ["106"]
    assert runs("one thirty five") == ["135"] and runs("eight eight three") == ["883"]
def test_time_and_phone():
    assert norm("time", "8:15 a.m.") == "8:15 am" and said("time", "11:00 AM", "caller: uh eleven a m")
    assert not said("phone", "883-838-7344", "caller: eight eight three")
def test_invented_value_is_flagged():
    assert trace_check({"reason": "check balance", "fields": {"account balance": "215", "balance check account type": "savings"}},
                       "agent: your savings balance is one hundred and twenty five dollars")
def test_same_accounts_flagged():
    d = {"reason": "transfer money", "fields": {"transfer amount": "99", "transfer source account": "savings", "transfer destination account": "savings"}}
    assert "source and destination accounts are the same" in trace_check(d, "caller: ninety nine dollars savings checking")
