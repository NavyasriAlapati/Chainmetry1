from streamlit.testing.v1 import AppTest
from chainmetry import config as C


def test_unified_dashboard_and_interactions():
    a=AppTest.from_file(str(C.ROOT/'dashboard/app.py')).run(timeout=45)
    assert not a.exception
    assert len(a.tabs)==8
    # Exercise alternate historic BTS port and zero-budget action scenario.
    next(s for s in a.selectbox if s.label=='Port group').select('Savannah')
    next(s for s in a.number_input if s.label=='Scenario receiver budget (USD)').set_value(0.)
    a.run(timeout=45)
    assert not a.exception
    next(b for b in a.button if b.label=='Check distribution drift for filtered shipments').click()
    a.run(timeout=45)
    assert not a.exception
    # Round 4 modules: no external API calls in UI regression.
    next(s for s in a.selectbox if s.label=='Assistant shipment ID').select('SH006337')
    next(s for s in a.number_input if s.label=='Assistant receiver budget (USD)').set_value(0.)
    next(s for s in a.number_input if s.label=='False-alert cost (USD)').set_value(200.)
    a.run(timeout=45)
    assert not a.exception
    assert any(m.label=='Reduction vs cheapest naive reference' and m.value.startswith('-') for m in a.metric)
    assert any('No positive-benefit action' in t.value for t in a.text)
